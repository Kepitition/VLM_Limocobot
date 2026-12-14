"""Thor server for the VLM go-to-object test: the robot API (../ROBOT_API.md) + the operator panel.

Runs in the vla_lab image (Python 3.12, stdlib HTTP only). Start with run_server.sh, which mounts a frozen VLM
folder read-only at /deploy and takes the GPU lock:
    bash run_server.sh                                              old version (robot_test_2026-12-01)
    VLM_DEPLOY=robot_test_search_2026-12-02 bash run_server.sh      search version (deploy.json, point format)
    VLM_DEPLOY=robot_test_action_2026-12-09 bash run_server.sh      action version (deploy.json, "master" format)

    python server.py --deploy /deploy --runs /runs --port 8765

One instruction = one task. The server keeps the task's state; the robot only does single, checked commands.
- old version (no action field): go_to if found with depth and a goal, otherwise none. Drive drives.
- search version: go_to -> Drive; search -> Turn (30 deg left, then a new frame with the same instruction, at most
  12 turns); none -> nothing.
- action version (answer_format "master"; every frame has a phase, "approach" at the start of every instruction):
    approach go_to   -> Drive (Nav2, at most 8 drives), then a new approach frame
    approach reached -> Continue: the next frame with phase "arrived" (no motion)
    approach search  -> Turn (as in the search version), then a new approach frame
    approach none    -> Ask again (same phase)
    arrived do_motion -> Do <motion> around "center" (the robot's waypoint primitives), then the task is done.
                     If the model's centre is "default" (no depth at the object: close up, the box is below the
                     depth image's last row, 400), the server uses the reached answer's floor point instead (see
                     _fix_center); the model's own centre is kept as center_vlm.
    arrived done / unsupported -> the task ends, nothing moves
    arrived none     -> Ask again
The panel's Drive button does whichever of these steps the answer allows. With Auto on, the server presses Drive /
Turn itself (at most 3 Ask-agains in a row). Stop always works: it cancels on the robot, turns Auto off, drops
queued drive / turn / motion commands, and no new frame is taken after it.
"""
import argparse
import datetime
import email.parser
import email.policy
import io
import json
import math
import os
import queue
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROBOT_GOAL_KEYS = ("action", "phase", "found", "frame", "x", "y", "yaw", "no_depth", "label", "distance_m",
                   "goal_odom", "motion", "motion_raw", "center", "center_source", "center_odom")
ACTIONS = ("go_to", "search", "none", "reached", "do_motion", "done", "unsupported")
PHASES = ("approach", "arrived")
MAX_SEARCH_TURNS = 12      # 12 x 30 deg = a full turn (the robot checks this too)
MAX_APPROACH_STEPS = 8     # go_to drives per instruction (the robot checks this too)
MAX_AUTO_ASKS = 3          # Auto asks again at most this many times in a row after "none"
CENTER_BEHIND_FLOOR_M = 0.10   # the box's middle is about this far behind its floor point (front edge)
OLD_DEPLOY = {"prompt_path": "prompts/go_to_object_v1.txt", "models_path": "configs/models.json"}
COMMANDS = ("drive", "turn", "motion")   # the robot commands that move it


def load_deploy(deploy_dir: str) -> dict:
    """-> {"kind": "old" | "point" | "master", "kw": LiveVLM kwargs (None for master: use from_deploy),
    "name": a version description, "motions": the motion names from configs/actions.json (master only)}."""
    name = os.path.basename(os.path.normpath(deploy_dir))
    p = os.path.join(deploy_dir, "deploy.json")
    if not os.path.exists(p):
        return {"kind": "old", "kw": dict(OLD_DEPLOY), "motions": None,
                "name": "%s (old: go_to_object_v1, no search)" % name}
    with open(p) as f:
        d = json.load(f)
    if d.get("answer_format") == "master":
        with open(os.path.join(deploy_dir, d["actions"])) as f:
            motions = list(json.load(f))
        return {"kind": "master", "kw": None, "motions": motions,
                "name": "%s (deploy.json: %s, master format, motions %s)" % (
                    name, os.path.basename(d["prompt"]), "/".join(motions))}
    kw = {"prompt_path": d["prompt"], "models_path": d["models"], "method": d["method"]}
    return {"kind": "point", "kw": kw, "motions": None,
            "name": "%s (deploy.json: %s, method %s)" % (name, os.path.basename(d["prompt"]), d["method"])}


def action_of(res: Optional[dict]) -> Optional[str]:
    """The result's action; the old VLM folder sends none: go_to if found with depth and a goal, otherwise none."""
    if res is None:
        return None
    if "action" in res:
        return res["action"] if res["action"] in ACTIONS else "none"
    ok = res.get("found") is True and res.get("no_depth") is False and all(
        res.get(k) is not None for k in ("x", "y", "yaw"))
    return "go_to" if ok else "none"


def parse_multipart(content_type: str, body: bytes) -> Dict[str, bytes]:
    """multipart/form-data -> {part name: bytes}."""
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body)
    out = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name:
            out[name] = part.get_payload(decode=True)
    return out


class VLMServer:
    def __init__(self, live_factory: Callable[[], object], runs_dir: str, robot_timeout: float = 25.0,
                 version: str = "?", master: bool = False, motions: Optional[List[str]] = None):
        self.live_factory, self.runs_dir, self.robot_timeout = live_factory, runs_dir, robot_timeout
        self.version, self.master, self.motions = version, master, list(motions or [])
        self.auto = False
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.cmds = []                       # robot command queue (deliver once; stop first)
        self.reqs: Dict[str, dict] = {}      # req_id -> request record
        self.order = []                      # req_ids, oldest first
        self.current: Optional[str] = None
        self.n = 0
        self.vlm = "loading"
        self.robot_last_poll: Optional[float] = None
        self.robot_status: Optional[dict] = None
        self.jobs = queue.Queue()
        self.httpd = None
        self._stop = threading.Event()

    # --- model worker ---------------------------------------------------------------------
    def _worker(self):
        try:
            live = self.live_factory()
            with self.lock:
                self.vlm = "ready"
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            with self.lock:
                self.vlm = "error: %s" % e
            return
        while not self._stop.is_set():
            try:
                rid = self.jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            r = self.reqs[rid]
            with self.lock:
                r["stage"] = "running_vlm"
                r["t_vlm_start"] = time.time()
            try:
                meta = r["meta"]
                rgb = Image.open(io.BytesIO(r["rgb_png"])).convert("RGB")
                depth = np.array(Image.open(io.BytesIO(r["depth_png"])))
                if depth.dtype != np.uint16:
                    depth = depth.astype(np.uint16)
                kw = {"T_odom_base": meta.get("T_odom_base")}
                if self.master:                      # older LiveVLM versions have no phase argument
                    kw["phase"] = r["phase"]
                res = live.infer(rgb, depth, meta["K"], meta["T_base_cam"], meta["instruction"], **kw)
                self._save(r, "vlm.json", json.dumps(res, indent=1, default=str).encode())   # as the model gave it
                res = self._fix_center(r, res)
                self._log_answer(r, res, time.time() - r["t_vlm_start"])
                print("[%s] VLM done: phase=%s action=%s motion=%s found=%s label=%r x=%s y=%s yaw=%s center=%s "
                      "step=%d turn=%d (%.1f s)" % (
                          rid, r["phase"], action_of(res), res.get("motion"), res.get("found"), res.get("label"),
                          res.get("x"), res.get("y"), res.get("yaw"), res.get("center"), r["steps"], r["turn"],
                          time.time() - r["t_vlm_start"]), flush=True)
                with self.lock:
                    r["result"], r["stage"] = res, "done"
                    self._on_result(r)
                    self._auto(rid)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                with self.lock:
                    r["stage"], r["error"] = "error", "%s: %s" % (type(e).__name__, e)

    # --- helpers --------------------------------------------------------------------------
    def _save(self, r, name, data: bytes):
        os.makedirs(r["dir"], exist_ok=True)
        with open(os.path.join(r["dir"], name), "wb") as f:
            f.write(data)

    def _event(self, r, **kw):
        kw["t"] = time.time()
        r["events"].append(kw)
        self._save(r, "events.jsonl", "".join(json.dumps(e, default=str) + "\n" for e in r["events"]).encode())

    def _log_answer(self, r, res, wall_s):
        """One line per VLM answer, for the whole day: runs/<date>/answers.jsonl."""
        keys = ("action", "phase", "motion", "motion_raw", "found", "label", "point_px", "center", "center_source",
                "center_odom", "center_vlm", "center_source_vlm", "object_base", "x", "y", "yaw", "distance_m", "no_depth", "depth_source", "parse_error", "latency_s",
                "raw_text")
        line = {"t": time.time(), "req_id": r["req_id"], "task": r["search_id"], "instruction": r["instruction"],
                "phase_sent": r["phase"], "step": r["steps"], "turn": r["turn"], "wall_s": round(wall_s, 2),
                "version": self.version}
        line.update({k: res.get(k) for k in keys})
        line["action_used"] = action_of(res)
        os.makedirs(os.path.dirname(r["dir"]), exist_ok=True)
        with open(os.path.join(os.path.dirname(r["dir"]), "answers.jsonl"), "a") as f:
            f.write(json.dumps(line, default=str) + "\n")

    def _fix_center(self, r, res) -> dict:
        """An arrived do_motion whose centre is the model's default (0.8 m ahead: no depth at the object) -> the
        centre from the reached answer's floor point (object_base, from the fitted floor plane, which works close
        up), CENTER_BEHIND_FLOOR_M farther along the robot -> point line, moved through odom into this frame."""
        if not (self.master and r["phase"] == "arrived" and res.get("action") == "do_motion"
                and res.get("center_source") == "default"):
            return res
        p = self.reqs.get(r.get("reached_rid") or "")
        fp = ((p or {}).get("result") or {}).get("object_base")
        if not fp or "meta" not in p or not p["meta"].get("T_odom_base") or not r["meta"].get("T_odom_base"):
            return res
        x, y = float(fp[0]), float(fp[1])
        d = math.hypot(x, y)
        k = (d + CENTER_BEHIND_FLOOR_M) / d if d > 1e-6 else 1.0
        c_odom = np.asarray(p["meta"]["T_odom_base"], float) @ np.array([x * k, y * k, 0.0, 1.0])
        c_here = np.linalg.inv(np.asarray(r["meta"]["T_odom_base"], float)) @ c_odom
        out = dict(res, center_vlm=res.get("center"), center_source_vlm=res.get("center_source"),
                   center=[round(float(c_here[0]), 3), round(float(c_here[1]), 3)],
                   center_odom=[round(float(c_odom[0]), 3), round(float(c_odom[1]), 3)],
                   center_source="reached_floor_point")
        print("[%s] centre: model default %s -> reached floor point of %s: %s (base_link)" % (
            r["req_id"], res.get("center"), p["req_id"], out["center"]), flush=True)
        with self.lock:
            self._event(r, what="center_fixed", center_vlm=res.get("center"), center=out["center"],
                        from_req=p["req_id"], floor_point=fp)
        return out

    def _queue(self, cmd):
        if cmd["cmd"] == "stop":
            self.cmds.insert(0, cmd)
        else:
            self.cmds.append(cmd)
        self.cond.notify_all()

    def _end_task(self, r, note):
        r["task_over"], r["note"] = True, note
        print("[%s] task %s over: %s" % (r["req_id"], r["search_id"], note), flush=True)

    # --- what the current answer allows -----------------------------------------------------
    def _ready(self, rid) -> (bool, str):
        r = self.reqs.get(rid)
        if r is None:
            return False, "unknown request %s" % rid
        if rid != self.current:
            return False, "%s is not the latest instruction (%s)" % (rid, self.current)
        if r["stage"] != "done":
            return False, "VLM has not finished (%s)" % r["stage"]
        return True, "ok"

    def _goal_checks(self, res) -> (bool, str):
        """The drive checks of the old and search versions (their wording is what the panel shows)."""
        if res.get("action") == "search":
            return False, "object not in view: the model says search (Turn)"
        if "action" in res and action_of(res) != "go_to":
            if res.get("found") is True and res.get("no_depth") is True:
                return False, "found, but no depth at the point: not moving"
            return False, "unreadable model answer (action none): not moving"
        if res.get("found") is not True:
            return False, "object not found"
        if res.get("no_depth") is not False:
            return False, "no depth at the object"
        if any(res.get(k) is None for k in ("x", "y", "yaw")):
            return False, "no goal (x/y/yaw missing)"
        return True, "ok"

    def _step(self, rid) -> (Optional[str], str, bool, str):
        """-> (kind, button label, allowed, reason). kind: drive | arrive | motion | ask (None: no step)."""
        ok, why = self._ready(rid)
        if not ok:
            return None, "Drive", False, why
        r = self.reqs[rid]
        res, a = r["result"], action_of(r["result"])
        if r["task_over"]:
            return None, "Drive", False, r["note"]
        if r["pending"]:
            return None, "Drive", False, "%s already sent" % r["pending"]
        if not self.master:
            ok, why = self._goal_checks(res)
            return ("drive" if ok else None), "Drive", ok, why
        if r["phase"] == "approach":
            if a == "go_to":
                ok, why = self._goal_checks(res)
                if ok and r["steps"] >= MAX_APPROACH_STEPS:
                    ok, why = False, "not reached after %d approach steps" % MAX_APPROACH_STEPS
                return ("drive" if ok else None), "Drive (step %d/%d)" % (r["steps"] + 1, MAX_APPROACH_STEPS), ok, why
            if a == "reached":
                return "arrive", "Continue: arrived frame", True, "ok"
            if a == "search":
                return None, "Drive", False, "object not in view: the model says search (Turn)"
            if a == "none":
                return "ask", "Ask again", True, "unreadable answer or no position: not moving"
            return None, "Drive", False, "action %s is not an approach action" % a
        if a == "do_motion":
            m = res.get("motion")
            if m not in self.motions:
                return None, "Drive", False, "motion %r is not in actions.json (%s)" % (m, ", ".join(self.motions))
            c = res.get("center")
            if not (isinstance(c, list) and len(c) == 2 and None not in c):
                return None, "Drive", False, "no centre for the motion"
            return "motion", "Do %s" % m, True, "ok"
        if a == "none":
            return "ask", "Ask again", True, "unreadable answer: not moving"
        return None, "Drive", False, "action %s: nothing to do" % a

    def _drivable(self, rid) -> (bool, str):
        _, _, ok, why = self._step(rid)
        return ok, why

    def _turnable(self, rid) -> (bool, str):
        ok, why = self._ready(rid)
        if not ok:
            return ok, why
        r = self.reqs[rid]
        a = action_of(r["result"])
        if a != "search":
            return False, "action is %s, not search" % a
        if r["task_over"]:
            return False, r["note"]
        if r["pending"] == "turn":
            return False, "turn %d already sent" % r["turn_pending"]
        if r["pending"]:
            return False, "%s already sent" % r["pending"]
        if r["turned"]:
            return False, "already turned (%s)" % (r["note"] or "send the instruction again")
        if r["turn"] >= MAX_SEARCH_TURNS:
            return False, "not found after a full turn (%d x 30 deg)" % MAX_SEARCH_TURNS
        return True, "ok"

    def _on_result(self, r):
        """A new answer for r: end the task where the answer (or a limit) says so."""
        a = action_of(r["result"])
        if not self.master:
            return
        if a == "done":
            self._end_task(r, "done: the instruction asks for no motion")
        elif a == "unsupported":
            self._end_task(r, "UNSUPPORTED motion %r: not moving, task ended" % r["result"].get("motion_raw"))
        elif a == "go_to" and r["steps"] >= MAX_APPROACH_STEPS:
            self._end_task(r, "not reached after %d approach steps" % MAX_APPROACH_STEPS)
        elif a == "search" and r["turn"] >= MAX_SEARCH_TURNS:
            self._end_task(r, "not found after a full turn (%d x 30 deg)" % MAX_SEARCH_TURNS)

    def _auto(self, rid):
        """With Auto on: act once on a finished answer."""
        r = self.reqs.get(rid)
        if not self.auto or r is None or r["acted"] or rid != self.current or r["stage"] != "done":
            return
        kind, _, ok, _ = self._step(rid)
        if ok:
            if kind == "ask" and r["asks"] >= MAX_AUTO_ASKS:
                r["note"] = "%d unreadable answers in a row: Auto waits for the operator" % (r["asks"] + 1)
                return
            self._do_step(rid, kind, "auto")
        elif self._turnable(rid)[0]:
            self._queue_turn(rid, "auto")

    # --- steps ---------------------------------------------------------------------------
    def _robot_goal(self, rid):
        return {k: self.reqs[rid]["result"].get(k) for k in ROBOT_GOAL_KEYS}

    def _do_step(self, rid, kind, who):
        r = self.reqs[rid]
        r.update(acted=True, stopped=False)
        if kind == "drive":
            goal = self._robot_goal(rid)
            r["pending"] = "drive"
            self._queue({"cmd": "drive", "req_id": rid, "search_id": r["search_id"], "step": r["steps"] + 1,
                         "goal": goal})
            self._event(r, what="drive_pressed", by=who, goal=goal)
        elif kind == "motion":
            goal = self._robot_goal(rid)
            r["pending"] = "motion"
            self._queue({"cmd": "motion", "req_id": rid, "search_id": r["search_id"], "goal": goal})
            self._event(r, what="motion_pressed", by=who, goal=goal)
        elif kind == "arrive":
            self._event(r, what="continue_pressed", by=who)
            new = self._new_req(r["instruction"], r["search_id"], r["turn"], r["steps"], "arrived", 0,
                                reached_rid=rid)
            r["note"] = "reached -> arrived frame %s" % new
        elif kind == "ask":
            self._event(r, what="ask_again_pressed", by=who)
            new = self._new_req(r["instruction"], r["search_id"], r["turn"], r["steps"], r["phase"], r["asks"] + 1,
                                reached_rid=r.get("reached_rid"))
            r["note"] = "asked again -> %s" % new

    def _queue_turn(self, rid, who):
        r = self.reqs[rid]
        n = r["turn"] + 1
        goal = self._robot_goal(rid)
        r.update(acted=True, pending="turn", turn_pending=n, stopped=False, note=None)
        self._queue({"cmd": "turn", "req_id": rid, "search_id": r["search_id"], "turn": n, "angle_deg": 30,
                     "goal": goal})
        self._event(r, what="turn_pressed", by=who, turn=n)

    # --- operations -----------------------------------------------------------------------
    def _new_req(self, text: str, search_id: Optional[str] = None, turn: int = 0, steps: int = 0,
                 phase: str = "approach", asks: int = 0, reached_rid: Optional[str] = None) -> str:
        self.n += 1
        rid = "r%d_%s" % (self.n, datetime.datetime.now().strftime("%H%M%S"))
        d = os.path.join(self.runs_dir, datetime.date.today().isoformat(), rid)
        self.reqs[rid] = {"req_id": rid, "instruction": text, "stage": "waiting_frame", "result": None,
                          "error": None, "t": time.time(), "dir": d, "events": [], "search_id": search_id or rid,
                          "phase": phase, "turn": turn, "steps": steps, "asks": asks, "pending": None,
                          "turn_pending": None, "turned": False, "task_over": False, "acted": False,
                          "stopped": False, "note": None, "reached_rid": reached_rid}
        self.order.append(rid)
        self.current = rid
        self._event(self.reqs[rid], what="instruct", instruction=text, search_id=search_id or rid, phase=phase,
                    turn=turn, step=steps, asks=asks)
        cmd = {"cmd": "capture", "req_id": rid, "instruction": text}
        if self.master:
            cmd["phase"] = phase
        self._queue(cmd)
        return rid

    def instruct(self, text: str, phase: str = "approach") -> str:
        with self.lock:
            return self._new_req(text, phase=phase)

    def frame(self, parts: Dict[str, bytes]) -> (int, dict):
        meta = json.loads(parts["meta"])
        rid = meta.get("req_id")
        with self.lock:
            r = self.reqs.get(rid)
            if r is None:
                return 400, {"ok": False, "error": "unknown req_id %r" % rid}
            if self.master and meta.get("phase") in PHASES and meta["phase"] != r["phase"]:
                self._event(r, what="phase_from_robot", asked=r["phase"], got=meta["phase"])
                r["phase"] = meta["phase"]
            r.update(meta=meta, rgb_png=parts["rgb"], depth_png=parts["depth"], stage="queued_vlm")
            self._event(r, what="frame", phase=meta.get("phase"))
        self._save(r, "rgb.png", parts["rgb"])
        self._save(r, "depth.png", parts["depth"])
        self._save(r, "meta.json", json.dumps(meta, indent=1).encode())
        self.jobs.put(rid)
        return 200, {"ok": True}

    def drive(self, rid) -> (int, dict):
        """The panel's Drive button: the next step the answer allows (drive / continue / motion / ask again)."""
        with self.lock:
            kind, _, ok, why = self._step(rid)
            if not ok:
                return 409, {"ok": False, "reason": why}
            self._do_step(rid, kind, "operator")
        return 200, {"ok": True, "step": kind}

    def turn(self, rid) -> (int, dict):
        with self.lock:
            ok, why = self._turnable(rid)
            if not ok:
                return 409, {"ok": False, "reason": why}
            self._queue_turn(rid, "operator")
        return 200, {"ok": True}

    def set_auto(self, on: bool):
        with self.lock:
            self.auto = bool(on)
            print("auto %s" % ("ON" if self.auto else "off"), flush=True)
            if self.current:
                self._event(self.reqs[self.current], what="auto", on=self.auto)
                self._auto(self.current)

    def stop_robot(self):
        """Always works: cancel on the robot, Auto off, drop queued drive/turn/motion commands, no new frame after."""
        with self.lock:
            self.auto = False
            for c in [c for c in self.cmds if c["cmd"] in COMMANDS]:
                self.cmds.remove(c)
                r = self.reqs.get(c["req_id"])
                if r is not None:
                    r["pending"] = r["turn_pending"] = None
            self._queue({"cmd": "stop"})
            if self.current:
                r = self.reqs[self.current]
                r["stopped"] = True
                r["note"] = "stopped by the operator (Auto off)"
                self._event(r, what="stop_pressed")

    def poll(self, wait: float) -> dict:
        end = time.time() + min(wait, 60)
        with self.lock:
            self.robot_last_poll = time.time()
            while not self.cmds:
                left = end - time.time()
                if left <= 0:
                    self.robot_last_poll = time.time()
                    return {"cmd": "none"}
                self.cond.wait(left)
            self.robot_last_poll = time.time()
            return self.cmds.pop(0)

    def status(self, st: dict):
        with self.lock:
            self.robot_status = st
            r = self.reqs.get(st.get("req_id"))
            if r is not None:
                self._event(r, what="robot", state=st.get("state"), detail=st.get("detail"))
                if r["pending"]:
                    self._robot_done(r, st.get("state"), st.get("detail") or "")
        print("[%s] robot: %s %s" % (st.get("req_id"), st.get("state"), st.get("detail", "")), flush=True)

    def _next_frame_ok(self, r, what) -> bool:
        if r["stopped"]:
            r["note"] = "%s, then stopped: send the instruction again to continue" % what
            return False
        if r["req_id"] != self.current:
            r["note"] = "%s; a newer instruction was sent" % what
            return False
        return True

    def _robot_done(self, r, state, detail):
        """A robot status for r's pending command."""
        kind = r["pending"]
        failed = state in ("refused", "failed", "stopped", "capture_failed")
        if kind == "turn":
            n = r["turn_pending"]
            if state == "turned":
                r["pending"] = r["turn_pending"] = None
                r["turned"] = True
                if not self._next_frame_ok(r, "turn %d done" % n):
                    return
                if n >= MAX_SEARCH_TURNS:
                    self._end_task(r, "not found after a full turn (%d x 30 deg)" % MAX_SEARCH_TURNS)
                    return
                new = self._new_req(r["instruction"], r["search_id"], n, r["steps"], "approach", 0)
                r["note"] = "turn %d done -> %s" % (n, new)
            elif failed:
                r["pending"] = r["turn_pending"] = None
                r["note"] = "turn %d %s: %s" % (n, state, detail)
        elif kind == "drive":
            if state == "arrived":
                r["pending"] = None
                if not self.master:
                    r["note"] = "arrived: %s" % detail
                    return
                n = r["steps"] + 1
                if not self._next_frame_ok(r, "drive %d arrived" % n):
                    return
                new = self._new_req(r["instruction"], r["search_id"], r["turn"], n, "approach", 0)
                r["note"] = "drive %d/%d arrived -> %s" % (n, MAX_APPROACH_STEPS, new)
            elif failed:
                r["pending"] = None
                r["note"] = "drive %s: %s" % (state, detail)
        elif kind == "motion":
            if state == "motion_done":
                r["pending"] = None
                self._end_task(r, "DONE: %s" % detail)
            elif state == "refused":
                r["pending"] = None
                r["note"] = "motion refused: %s" % detail
            elif failed:
                r["pending"] = None
                self._end_task(r, "motion %s: %s (task ended)" % (state, detail))

    def state(self) -> dict:
        with self.lock:
            now = time.time()
            # the robot long-polls for up to 20 s, and the time is updated at the start and end of each poll
            polling = self.robot_last_poll is not None and now - self.robot_last_poll < self.robot_timeout
            cur = None
            if self.current:
                r = self.reqs[self.current]
                kind, label, ok, why = self._step(self.current)
                tok, twhy = self._turnable(self.current)
                res = r["result"]
                cur = {"req_id": r["req_id"], "instruction": r["instruction"], "stage": r["stage"],
                       "error": r["error"], "has_frame": "rgb_png" in r, "drivable": ok, "why_not": why,
                       "step_kind": kind, "step_label": label, "phase": r["phase"],
                       "action": action_of(res), "turnable": tok, "why_no_turn": twhy, "turn": r["turn"],
                       "max_turns": MAX_SEARCH_TURNS, "steps": r["steps"], "max_steps": MAX_APPROACH_STEPS,
                       "asks": r["asks"], "pending": r["pending"], "turn_pending": r["turn_pending"],
                       "note": r["note"], "task_over": r["task_over"], "search_id": r["search_id"],
                       "result": {k: v for k, v in res.items() if k != "raw_text"} if res else None,
                       "raw_text": res.get("raw_text") if res else None,
                       "vlm_running_s": round(now - r["t_vlm_start"], 1) if r["stage"] == "running_vlm" else None}
            hist = []
            for rid in self.order[-10:][::-1]:
                h, res = self.reqs[rid], self.reqs[rid]["result"] or {}
                hist.append({"req_id": rid, "instruction": h["instruction"], "stage": h["stage"],
                             "phase": h["phase"], "label": res.get("label"), "found": res.get("found"),
                             "turn": h["turn"], "steps": h["steps"], "action": action_of(h["result"]),
                             "motion": res.get("motion")})
            return {"vlm": self.vlm, "version": self.version, "master": self.master, "motions": self.motions,
                    "auto": self.auto, "current": cur, "history": hist,
                    "robot": {"connected": polling, "status": self.robot_status,
                              "last_poll_s_ago": None if self.robot_last_poll is None
                              else round(now - self.robot_last_poll, 1)}}

    def frame_png(self, rid, name) -> Optional[bytes]:
        r = self.reqs.get(rid)
        return r.get(name + "_png") if r else None

    # --- HTTP -----------------------------------------------------------------------------
    def _handler(self):
        srv = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, code, body: bytes, ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code, obj):
                self._send(code, json.dumps(obj, default=str).encode())

            def _body(self) -> bytes:
                return self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))

            def do_GET(self):
                u = urlparse(self.path)
                if u.path == "/robot/poll":
                    return self._json(200, srv.poll(float(parse_qs(u.query).get("wait", ["20"])[0])))
                if u.path in ("/", "/index.html"):
                    with open(os.path.join(HERE, "panel.html"), "rb") as f:
                        return self._send(200, f.read(), "text/html; charset=utf-8")
                if u.path == "/api/state":
                    return self._json(200, srv.state())
                p = u.path.split("/")
                if len(p) == 5 and p[1] == "api" and p[2] == "frame" and p[4] in ("rgb.png", "depth.png"):
                    data = srv.frame_png(p[3], p[4][:-4])
                    return self._send(200, data, "image/png") if data else self._json(404, {"error": "no frame"})
                self._json(404, {"error": "not found"})

            def do_POST(self):
                u = urlparse(self.path)
                body = self._body()
                try:
                    if u.path == "/robot/frame":
                        return self._json(*srv.frame(parse_multipart(self.headers["Content-Type"], body)))
                    js = json.loads(body or b"{}")
                    if u.path == "/robot/status":
                        srv.status(js)
                        return self._json(200, {"ok": True})
                    if u.path == "/api/instruct":
                        text = str(js.get("instruction", "")).strip()
                        phase = js.get("phase") or "approach"
                        if not text:
                            return self._json(400, {"ok": False, "reason": "empty instruction"})
                        if phase not in PHASES:
                            return self._json(400, {"ok": False, "reason": "phase must be approach or arrived"})
                        return self._json(200, {"ok": True, "req_id": srv.instruct(text, phase)})
                    if u.path == "/api/drive":
                        return self._json(*srv.drive(js.get("req_id")))
                    if u.path == "/api/turn":
                        return self._json(*srv.turn(js.get("req_id")))
                    if u.path == "/api/auto":
                        srv.set_auto(js.get("on") is True)
                        return self._json(200, {"ok": True, "auto": srv.auto})
                    if u.path == "/api/stop":
                        srv.stop_robot()
                        return self._json(200, {"ok": True})
                except (ValueError, KeyError) as e:
                    return self._json(400, {"ok": False, "error": "%s: %s" % (type(e).__name__, e)})
                self._json(404, {"error": "not found"})

        return H

    def start(self, host: str = "0.0.0.0", port: int = 8765):
        threading.Thread(target=self._worker, daemon=True).start()
        self.httpd = ThreadingHTTPServer((host, port), self._handler())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def stop(self):
        self._stop.set()
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deploy", default="/deploy", help="the frozen VLM folder (mounted read-only)")
    ap.add_argument("--deploy-name", default=None, help="its name on the Thor, for the log and the panel")
    ap.add_argument("--runs", default="/runs")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    os.chdir(args.deploy)              # LiveVLM's default prompt/config paths are relative to this folder
    sys.path.insert(0, args.deploy)    # `import vlm` -> the frozen copy
    dep = load_deploy(args.deploy)
    version = dep["name"]
    if args.deploy_name:
        version = args.deploy_name + version[version.index(" "):]
    print("VLM version: %s" % version, flush=True)
    if dep["kind"] == "master":
        print("LiveVLM.from_deploy(%r); infer(..., phase=...)" % args.deploy, flush=True)
    else:
        print("LiveVLM(%s)" % ", ".join("%s=%r" % kv for kv in dep["kw"].items()), flush=True)

    def factory():
        from vlm.live import LiveVLM
        t0 = time.time()
        print("loading the VLM (about 20 s) ...", flush=True)
        live = LiveVLM.from_deploy(args.deploy) if dep["kind"] == "master" else LiveVLM(**dep["kw"])
        print("VLM ready in %.0f s: %s -- %s" % (time.time() - t0, live.hf_id, version), flush=True)
        return live

    s = VLMServer(factory, args.runs, version=version, master=dep["kind"] == "master", motions=dep["motions"])
    s.start(args.host, args.port)
    print("server on port %d; panel: http://localhost:%d (via ssh -L %d:localhost:%d thor)" % (
        args.port, args.port, args.port, args.port), flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("stopping", flush=True)
        s.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
