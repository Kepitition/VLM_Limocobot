"""Stand-in for the Thor server (ROBOT_API.md, robot-api-1), for testing the robot side without the VLM.

Run on the robot (the bridge then uses http://127.0.0.1:8765 directly, no tunnel needed):
    python3 fake_server.py
Then type:
    capture <any instruction text>       e.g. capture Go to the water bottle.
    drive <x> <y> <yaw_deg>              a goal in base_link for the last capture, e.g. drive 0.5 0 0
    drive-bad found|no_depth|null        a goal the robot must refuse
    turn                                 a search turn (30 deg left) for the last capture; then type capture again
    arrived <any instruction text>       a capture with phase "arrived" (action version)
    motion circle|star|snake [cx cy]     a motion around the centre (base_link of the last capture; default 0.8 0)
    stop
    quit
Frames are saved to fake_runs/<req_id>/ (rgb.png, depth.png, meta.json).
"""
import argparse
import cgi
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, Optional
from urllib.parse import parse_qs, urlparse


class FakeServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 8765, out_dir: str = "fake_runs", verbose: bool = False):
        self.host, self.port, self.out_dir, self.verbose = host, port, out_dir, verbose
        self.frames: List[dict] = []
        self.statuses: List[dict] = []
        self._queue: List[dict] = []
        self._cond = threading.Condition()
        self._n = 0
        self.last_req_id: Optional[str] = None
        self.search_id = "fake_%d" % int(time.time())   # one search per fake-server run (the robot stops at 12 turns)
        self.turns = 0
        self._httpd = None

    # --- commands -------------------------------------------------------------------------
    def queue(self, cmd: dict) -> None:
        with self._cond:
            if cmd.get("cmd") == "stop":
                self._queue.insert(0, cmd)
            else:
                self._queue.append(cmd)
            self._cond.notify_all()

    def make_capture(self, instruction: str, phase: str = "approach") -> str:
        with self._cond:
            self._n += 1
            req_id = "r%d" % self._n
            self.last_req_id = req_id
        self.queue({"cmd": "capture", "req_id": req_id, "instruction": instruction, "phase": phase})
        return req_id

    def make_motion(self, name: str, cx: float = 0.8, cy: float = 0.0, req_id=None) -> None:
        goal = {"action": "do_motion", "phase": "arrived", "motion": name, "motion_raw": name, "found": True,
                "center": [cx, cy], "center_source": "fake", "label": "fake"}
        self.queue({"cmd": "motion", "req_id": req_id or self.last_req_id, "search_id": self.search_id,
                    "goal": goal})

    def make_drive(self, x, y, yaw, found=True, no_depth=False, req_id=None) -> None:
        goal = {"found": found, "frame": "base_link", "x": x, "y": y, "yaw": yaw, "no_depth": no_depth,
                "label": "fake", "distance_m": None if x is None else round(math.hypot(x, y) + 0.5, 3)}
        self.queue({"cmd": "drive", "req_id": req_id or self.last_req_id, "goal": goal})

    def make_turn(self, req_id=None) -> None:
        self.turns += 1
        goal = {"action": "search", "found": False, "frame": "base_link", "x": None, "y": None, "yaw": None,
                "no_depth": None, "label": "fake"}
        self.queue({"cmd": "turn", "req_id": req_id or self.last_req_id, "search_id": self.search_id,
                    "turn": self.turns, "goal": goal})

    def _take(self, wait: float) -> dict:
        end = time.time() + wait
        with self._cond:
            while not self._queue:
                left = end - time.time()
                if left <= 0:
                    return {"cmd": "none"}
                self._cond.wait(left)
            return self._queue.pop(0)

    # --- HTTP -----------------------------------------------------------------------------
    def _handler(self):
        server = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj, code=200):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                u = urlparse(self.path)
                if u.path != "/robot/poll":
                    return self._json({"error": "not found"}, 404)
                wait = float(parse_qs(u.query).get("wait", ["20"])[0])
                self._json(server._take(min(wait, 60)))

            def do_POST(self):
                u = urlparse(self.path)
                if u.path == "/robot/frame":
                    form = cgi.FieldStorage(fp=self.rfile, headers=self.headers,
                                            environ={"REQUEST_METHOD": "POST",
                                                     "CONTENT_TYPE": self.headers["Content-Type"]})
                    meta = json.loads(form["meta"].value)
                    d = os.path.join(server.out_dir, str(meta.get("req_id")))
                    os.makedirs(d, exist_ok=True)
                    for name in ("rgb", "depth"):
                        with open(os.path.join(d, name + ".png"), "wb") as f:
                            f.write(form[name].value)
                    with open(os.path.join(d, "meta.json"), "w") as f:
                        json.dump(meta, f)
                    server.frames.append(meta)
                    if server.verbose:
                        print("<< frame %s saved to %s  (%r)" % (meta.get("req_id"), d, meta.get("instruction")),
                              flush=True)
                    return self._json({"ok": True})
                if u.path == "/robot/status":
                    n = int(self.headers.get("Content-Length", 0))
                    st = json.loads(self.rfile.read(n) or b"{}")
                    server.statuses.append(st)
                    if server.verbose:
                        print("<< status %s: %s  %s" % (st.get("req_id"), st.get("state"), st.get("detail", "")),
                              flush=True)
                    return self._json({"ok": True})
                self._json({"error": "not found"}, 404)

        return H

    def start(self) -> None:
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._handler())
        self._httpd.daemon_threads = True
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    def stop(self) -> None:
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out-dir", default="fake_runs")
    args = ap.parse_args()
    s = FakeServer(port=args.port, out_dir=args.out_dir, verbose=True)
    s.start()
    print("fake Thor server on http://127.0.0.1:%d  (capture <text> | drive x y yaw_deg | drive-bad found|no_depth|null"
          " | turn | arrived <text> | motion circle|star|snake [cx cy] | stop | quit)" % args.port, flush=True)
    for line in sys.stdin:
        parts = line.strip().split(None, 1)
        if not parts:
            continue
        cmd, rest = parts[0], (parts[1] if len(parts) > 1 else "")
        try:
            if cmd == "capture" and rest:
                print(">> capture %s: %r" % (s.make_capture(rest), rest), flush=True)
            elif cmd == "drive":
                x, y, yaw_deg = (float(v) for v in rest.split())
                s.make_drive(x, y, math.radians(yaw_deg))
                print(">> drive %s: x=%.2f y=%.2f yaw=%.1f deg" % (s.last_req_id, x, y, yaw_deg), flush=True)
            elif cmd == "drive-bad" and rest in ("found", "no_depth", "null"):
                kw = {"found": dict(found=False), "no_depth": dict(no_depth=True), "null": {}}[rest]
                x = None if rest == "null" else 0.5
                s.make_drive(x, 0.0, 0.0, **kw)
                print(">> drive-bad (%s) %s" % (rest, s.last_req_id), flush=True)
            elif cmd == "arrived" and rest:
                print(">> capture %s (phase arrived): %r" % (s.make_capture(rest, "arrived"), rest), flush=True)
            elif cmd == "motion" and rest:
                a = rest.split()
                cx, cy = (float(a[1]), float(a[2])) if len(a) == 3 else (0.8, 0.0)
                s.make_motion(a[0], cx, cy)
                print(">> motion %s around (%.2f, %.2f) for %s" % (a[0], cx, cy, s.last_req_id), flush=True)
            elif cmd == "turn":
                s.make_turn()
                print(">> turn %d for %s (30 deg left)" % (s.turns, s.last_req_id), flush=True)
            elif cmd == "stop":
                s.queue({"cmd": "stop"})
                print(">> stop", flush=True)
            elif cmd == "quit":
                break
            else:
                print("?? capture <text> | drive x y yaw_deg | drive-bad found|no_depth|null | turn | arrived <text> | "
                      "motion circle|star|snake [cx cy] | stop | quit", flush=True)
        except ValueError:
            print("?? drive needs three numbers: x y yaw_deg", flush=True)
    s.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
