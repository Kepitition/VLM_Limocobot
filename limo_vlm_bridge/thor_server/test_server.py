"""Server tests with a stand-in model (no GPU). Run in the image:
    docker run --rm -v ~/limo_vlm_bridge:/b -w /b/thor_server vla_lab:hf-5.23.0 python -m pytest -q test_server.py
"""
import io
import json
import math
import os
import sys
import threading
import time
import urllib.request

import numpy as np
import pytest
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from server import (CENTER_BEHIND_FLOOR_M, MAX_APPROACH_STEPS, MAX_AUTO_ASKS, MAX_SEARCH_TURNS,  # noqa: E402
                    VLMServer, load_deploy, parse_multipart)
from thor_client import ThorClient  # noqa: E402  (the robot's real client)

PORT = 18766
BASE = "http://127.0.0.1:%d" % PORT

GOOD = {"found": True, "frame": "base_link", "x": 0.81, "y": -0.15, "yaw": -0.18, "distance_m": 1.32,
        "no_depth": False, "label": "bag", "point_px": [438.0, 244.0], "bbox_px": [351.0, 183.0, 529.0, 308.0],
        "latency_s": 0.1, "raw_text": "..."}


# the new (search) VLM: action field, no bbox (a point on the floor in front of the object)
GO_TO = dict(GOOD, action="go_to", bbox_px=None, method="B")
SEARCH = {"action": "search", "found": False, "frame": "base_link", "x": None, "y": None, "yaw": None,
          "distance_m": None, "no_depth": None, "label": None, "point_px": None, "bbox_px": None, "latency_s": 0.1,
          "raw_text": "..."}
NONE_NO_DEPTH = dict(GO_TO, action="none", no_depth=True, x=None, y=None, yaw=None)
NONE_UNREADABLE = dict(SEARCH, action="none")


class FakeLive:
    """results: one dict (always the same answer) or a list (one per call; the last one repeats)."""

    def __init__(self, result=None, delay=0.0):
        self.results = [dict(r) for r in result] if isinstance(result, list) else [dict(result or GOOD)]
        self.delay, self.calls = delay, []

    def infer(self, rgb, depth, K, T_base_cam, instruction, T_odom_base=None):
        self.calls.append({"size": rgb.size, "depth": (depth.shape, str(depth.dtype)), "instruction": instruction,
                           "T_odom_base": T_odom_base})
        time.sleep(self.delay)
        res = self.results[min(len(self.calls), len(self.results)) - 1]
        return dict(res, instruction=instruction)


def png(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="PNG")
    return b.getvalue()


RGB = png(np.full((480, 640, 3), 120, np.uint8))
DEPTH = png(np.full((400, 640), 1500, np.uint16))


def api(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def state():
    return json.loads(api("GET", "/api/state")[1])


def wait_for(pred, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = state()
        if pred(s):
            return s
        time.sleep(0.05)
    raise AssertionError("timeout; last state: %s" % json.dumps(state())[:500])


def make(tmp_path, live):
    s = VLMServer(lambda: live, str(tmp_path / "runs"))
    s.start("127.0.0.1", PORT)
    wait_for(lambda st: st["vlm"] == "ready")
    return s


@pytest.fixture
def srv(tmp_path):
    live = FakeLive()
    s = make(tmp_path, live)
    try:
        yield s, live, ThorClient(BASE, timeout=5)
    finally:
        s.stop()


def meta_for(req_id, instruction):
    return {"req_id": req_id, "instruction": instruction, "K": [489.27, 0, 325.64, 0, 489.27, 213.73, 0, 0, 1],
            "T_base_cam": np.eye(4).tolist(), "T_odom_base": np.eye(4).tolist(), "api": "robot-api-1"}


def instruct_and_frame(c, text="Go to the water bottle next to the door."):
    code, body = api("POST", "/api/instruct", {"instruction": text})
    assert code == 200
    cmd = c.poll(1)
    assert cmd["cmd"] == "capture" and cmd["instruction"] == text
    assert c.post_frame(meta_for(cmd["req_id"], text), RGB, DEPTH) == {"ok": True}
    return cmd["req_id"]


def test_parse_multipart_roundtrip():
    import requests
    p = requests.Request("POST", "http://x/", files={"meta": ("m.json", b'{"a":1}', "application/json"),
                                                     "rgb": ("rgb.png", RGB, "image/png")}).prepare()
    parts = parse_multipart(p.headers["Content-Type"], p.body)
    assert parts["meta"] == b'{"a":1}' and parts["rgb"] == RGB


def test_panel_served(srv):
    code, body = api("GET", "/")
    assert code == 200 and b"Drive" in body and b"Stop" in body


def test_free_text_instruction_reaches_robot_and_model(srv):
    s, live, c = srv
    rid = instruct_and_frame(c, "Go to the small red box, not the chair.")
    st = wait_for(lambda st: st["current"]["stage"] == "done")
    assert live.calls[-1]["instruction"] == "Go to the small red box, not the chair."
    assert live.calls[-1]["size"] == (640, 480) and live.calls[-1]["depth"] == ((400, 640), "uint16")
    assert live.calls[-1]["T_odom_base"] == np.eye(4).tolist()
    assert st["current"]["req_id"] == rid and st["current"]["result"]["label"] == "bag"
    assert st["current"]["drivable"] is True


def test_frame_image_served(srv):
    s, live, c = srv
    rid = instruct_and_frame(c)
    code, body = api("GET", "/api/frame/%s/rgb.png" % rid)
    assert code == 200 and body == RGB


def test_drive_queues_vlm_goal(srv):
    s, live, c = srv
    rid = instruct_and_frame(c)
    wait_for(lambda st: st["current"]["stage"] == "done")
    code, body = api("POST", "/api/drive", {"req_id": rid})
    assert code == 200, body
    cmd = c.poll(1)
    assert cmd["cmd"] == "drive" and cmd["req_id"] == rid
    assert cmd["goal"]["x"] == 0.81 and cmd["goal"]["found"] is True and cmd["goal"]["no_depth"] is False
    assert "raw_text" not in cmd["goal"]


def test_drive_refused_while_vlm_running(tmp_path):
    live = FakeLive(delay=1.5)
    s = make(tmp_path, live)
    try:
        c = ThorClient(BASE, timeout=5)
        rid = instruct_and_frame(c)
        code, body = api("POST", "/api/drive", {"req_id": rid})
        assert code == 409 and b"not finished" in body
    finally:
        s.stop()


@pytest.mark.parametrize("change,reason", [({"found": False}, b"not found"), ({"no_depth": True}, b"no depth"),
                                           ({"x": None}, b"no goal")])
def test_drive_refused_for_unusable_goal(tmp_path, change, reason):
    live = FakeLive(dict(GOOD, **change))
    s = make(tmp_path, live)
    try:
        c = ThorClient(BASE, timeout=5)
        rid = instruct_and_frame(c)
        st = wait_for(lambda st: st["current"]["stage"] == "done")
        assert st["current"]["drivable"] is False
        code, body = api("POST", "/api/drive", {"req_id": rid})
        assert code == 409 and reason in body
        assert c.poll(1) == {"cmd": "none"}
    finally:
        s.stop()


def test_drive_refused_for_old_request(srv):
    s, live, c = srv
    old = instruct_and_frame(c, "Go to the bag.")
    wait_for(lambda st: st["current"]["stage"] == "done")
    instruct_and_frame(c, "Go to the chair.")
    code, body = api("POST", "/api/drive", {"req_id": old})
    assert code == 409 and b"not the latest" in body


def test_stop_jumps_queue(srv):
    s, live, c = srv
    api("POST", "/api/instruct", {"instruction": "Go to the bag."})
    api("POST", "/api/stop", {})
    assert c.poll(1) == {"cmd": "stop"}
    assert c.poll(1)["cmd"] == "capture"


def test_empty_instruction_rejected(srv):
    code, body = api("POST", "/api/instruct", {"instruction": "   "})
    assert code == 400


def test_robot_status_and_connection_shown(srv):
    s, live, c = srv
    assert state()["robot"]["connected"] is False
    c.poll(0.1)
    c.post_status("r1", "arrived", "Nav2 succeeded in 3.3 s")
    st = state()
    assert st["robot"]["connected"] is True
    assert st["robot"]["status"]["state"] == "arrived"


def test_unknown_frame_rejected(srv):
    s, live, c = srv
    from thor_client import ThorUnavailable
    with pytest.raises(ThorUnavailable):
        c.post_frame(meta_for("nope", "x"), RGB, DEPTH)


def test_run_logged(srv, tmp_path):
    s, live, c = srv
    rid = instruct_and_frame(c)
    wait_for(lambda st: st["current"]["stage"] == "done")
    dirs = [d for d, _, f in os.walk(str(tmp_path / "runs")) if "vlm.json" in f]
    assert len(dirs) == 1 and dirs[0].endswith(rid)
    assert set(os.listdir(dirs[0])) >= {"rgb.png", "depth.png", "meta.json", "vlm.json"}


# --- deploy.json (old / new VLM folder) --------------------------------------------------------

def test_load_deploy_old_folder(tmp_path):
    dep = load_deploy(str(tmp_path))
    assert dep["kind"] == "old" and dep["motions"] is None
    assert dep["kw"] == {"prompt_path": "prompts/go_to_object_v1.txt", "models_path": "configs/models.json"}
    assert "old" in dep["name"]


def test_load_deploy_new_folder(tmp_path):
    (tmp_path / "deploy.json").write_text(json.dumps(
        {"prompt": "prompts/go_to_object_search_v4.txt", "models": "configs/models.json", "method": "B"}))
    dep = load_deploy(str(tmp_path))
    assert dep["kind"] == "point"
    assert dep["kw"] == {"prompt_path": "prompts/go_to_object_search_v4.txt", "models_path": "configs/models.json",
                         "method": "B"}
    assert "method B" in dep["name"] and "search_v4" in dep["name"]


# --- actions ------------------------------------------------------------------------------------

def server_with(tmp_path, results, delay=0.0):
    live = FakeLive(results, delay)
    return make(tmp_path, live), live, ThorClient(BASE, timeout=5)


def done_state(rid):
    return wait_for(lambda st: st["current"]["req_id"] == rid and st["current"]["stage"] == "done")


def test_old_result_without_action_drives_as_before(srv):
    s, live, c = srv
    rid = instruct_and_frame(c)
    st = done_state(rid)
    assert st["current"]["action"] == "go_to" and st["current"]["turnable"] is False
    assert api("POST", "/api/drive", {"req_id": rid})[0] == 200
    assert c.poll(1)["goal"]["action"] is None      # old folder: no action field; the robot treats it as before


def test_go_to_action_sent_to_robot_and_null_bbox_ok(tmp_path):
    s, live, c = server_with(tmp_path, GO_TO)
    try:
        rid = instruct_and_frame(c)
        st = done_state(rid)
        assert st["current"]["drivable"] is True and st["current"]["result"]["bbox_px"] is None
        assert api("POST", "/api/drive", {"req_id": rid})[0] == 200
        assert c.poll(1)["goal"]["action"] == "go_to"
    finally:
        s.stop()


@pytest.mark.parametrize("res,why", [(NONE_NO_DEPTH, "no depth at the point"),
                                     (NONE_UNREADABLE, "unreadable"), (SEARCH, "not in view")])
def test_not_drivable_actions_show_reason(tmp_path, res, why):
    s, live, c = server_with(tmp_path, res)
    try:
        rid = instruct_and_frame(c)
        st = done_state(rid)
        assert st["current"]["drivable"] is False and why in st["current"]["why_not"]
        code, body = api("POST", "/api/drive", {"req_id": rid})
        assert code == 409 and c.poll(0.3) == {"cmd": "none"}
    finally:
        s.stop()


def test_none_action_is_not_turnable(tmp_path):
    s, live, c = server_with(tmp_path, NONE_NO_DEPTH)
    try:
        rid = instruct_and_frame(c)
        assert done_state(rid)["current"]["turnable"] is False
        code, body = api("POST", "/api/turn", {"req_id": rid})
        assert code == 409 and b"not search" in body
    finally:
        s.stop()


# --- search turns -------------------------------------------------------------------------------

def test_turn_then_new_frame_with_same_instruction(tmp_path):
    s, live, c = server_with(tmp_path, [SEARCH, GO_TO])
    try:
        text = "Find the blue chair."
        rid = instruct_and_frame(c, text)
        st = done_state(rid)
        assert st["current"]["action"] == "search" and st["current"]["turnable"] is True
        assert st["current"]["turn"] == 0 and st["current"]["max_turns"] == MAX_SEARCH_TURNS == 12
        assert api("POST", "/api/turn", {"req_id": rid})[0] == 200
        cmd = c.poll(1)
        assert cmd["cmd"] == "turn" and cmd["req_id"] == rid and cmd["turn"] == 1 and cmd["search_id"] == rid
        assert cmd["goal"]["action"] == "search"
        assert api("POST", "/api/turn", {"req_id": rid})[0] == 409      # already sent
        assert c.poll(0.3) == {"cmd": "none"}                            # no capture while turning
        c.post_status(rid, "turning", "")
        assert c.poll(0.3) == {"cmd": "none"}
        c.post_status(rid, "turned", "turn 1/12: 30.1 deg")
        cap = c.poll(1)
        assert cap["cmd"] == "capture" and cap["instruction"] == text and cap["req_id"] != rid
        assert c.post_frame(meta_for(cap["req_id"], text), RGB, DEPTH) == {"ok": True}
        st = done_state(cap["req_id"])
        assert st["current"]["turn"] == 1 and st["current"]["action"] == "go_to" and st["current"]["drivable"]
    finally:
        s.stop()


def test_turn_failed_does_not_capture(tmp_path):
    s, live, c = server_with(tmp_path, SEARCH)
    try:
        rid = instruct_and_frame(c)
        done_state(rid)
        api("POST", "/api/turn", {"req_id": rid})
        c.poll(1)
        c.post_status(rid, "failed", "turned only 8 deg")
        assert c.poll(0.3) == {"cmd": "none"}
        st = state()
        assert st["current"]["req_id"] == rid and "turned only 8 deg" in st["current"]["note"]
        assert st["current"]["turnable"] is True          # the operator may try again
    finally:
        s.stop()


def run_search(c, text, n_turns):
    """Answer `search` n_turns times like the robot would; returns the last req_id."""
    rid = instruct_and_frame(c, text)
    for i in range(n_turns):
        done_state(rid)
        assert api("POST", "/api/turn", {"req_id": rid})[0] == 200, i
        assert c.poll(1)["turn"] == i + 1
        c.post_status(rid, "turned", "")
        cap = c.poll(1)
        if cap["cmd"] == "none":
            return rid
        rid = cap["req_id"]
        c.post_frame(meta_for(rid, text), RGB, DEPTH)
    return rid


def test_search_stops_after_full_turn(tmp_path):
    s, live, c = server_with(tmp_path, SEARCH)
    try:
        rid = run_search(c, "Find the umbrella.", 12)
        st = state()
        assert st["current"]["req_id"] == rid and st["current"]["turn"] == 11
        assert "not found after a full turn" in st["current"]["note"]
        assert len(live.calls) == 12                       # no frame after the 12th turn (same view as the first)
        assert st["current"]["turnable"] is False
        assert api("POST", "/api/turn", {"req_id": rid})[0] == 409
        assert c.poll(0.3) == {"cmd": "none"}
    finally:
        s.stop()


def test_new_instruction_starts_new_search(tmp_path):
    s, live, c = server_with(tmp_path, SEARCH)
    try:
        run_search(c, "Find the umbrella.", 2)
        rid = instruct_and_frame(c, "Find the cup.")
        st = done_state(rid)
        assert st["current"]["turn"] == 0
        api("POST", "/api/turn", {"req_id": rid})
        cmd = c.poll(1)
        assert cmd["turn"] == 1 and cmd["search_id"] == rid
    finally:
        s.stop()


# --- auto mode / stop -----------------------------------------------------------------------------

def test_auto_off_by_default(tmp_path):
    s, live, c = server_with(tmp_path, GO_TO)
    try:
        assert state()["auto"] is False
        rid = instruct_and_frame(c)
        done_state(rid)
        assert c.poll(0.5) == {"cmd": "none"}
    finally:
        s.stop()


def test_auto_runs_search_then_drive(tmp_path):
    s, live, c = server_with(tmp_path, [SEARCH, SEARCH, GO_TO])
    try:
        assert api("POST", "/api/auto", {"on": True})[0] == 200 and state()["auto"] is True
        text = "Go to the plant."
        rid = instruct_and_frame(c, text)
        for i in (1, 2):
            cmd = c.poll(2)
            assert cmd["cmd"] == "turn" and cmd["turn"] == i
            c.post_status(rid, "turned", "")
            cap = c.poll(1)
            assert cap["cmd"] == "capture"
            rid = cap["req_id"]
            c.post_frame(meta_for(rid, text), RGB, DEPTH)
        cmd = c.poll(2)
        assert cmd["cmd"] == "drive" and cmd["req_id"] == rid and cmd["goal"]["action"] == "go_to"
        assert c.poll(0.3) == {"cmd": "none"}               # acted once
    finally:
        s.stop()


def test_auto_does_nothing_on_none(tmp_path):
    s, live, c = server_with(tmp_path, NONE_NO_DEPTH)
    try:
        api("POST", "/api/auto", {"on": True})
        rid = instruct_and_frame(c)
        done_state(rid)
        assert c.poll(0.5) == {"cmd": "none"}
    finally:
        s.stop()


def test_auto_switched_on_acts_on_current_result(tmp_path):
    s, live, c = server_with(tmp_path, SEARCH)
    try:
        rid = instruct_and_frame(c)
        done_state(rid)
        assert c.poll(0.3) == {"cmd": "none"}
        api("POST", "/api/auto", {"on": True})
        assert c.poll(1)["cmd"] == "turn"
    finally:
        s.stop()


def test_stop_turns_auto_off_and_drops_queued_motion(tmp_path):
    s, live, c = server_with(tmp_path, SEARCH)
    try:
        rid = instruct_and_frame(c)
        done_state(rid)
        api("POST", "/api/turn", {"req_id": rid})
        api("POST", "/api/auto", {"on": True})
        api("POST", "/api/stop", {})
        assert c.poll(1) == {"cmd": "stop"}
        assert c.poll(0.3) == {"cmd": "none"}               # the queued turn was dropped
        st = state()
        assert st["auto"] is False and st["current"]["turnable"] is True
    finally:
        s.stop()


def test_stop_during_turn_does_not_capture(tmp_path):
    s, live, c = server_with(tmp_path, SEARCH)
    try:
        api("POST", "/api/auto", {"on": True})
        rid = instruct_and_frame(c)
        assert c.poll(2)["cmd"] == "turn"
        api("POST", "/api/stop", {})
        assert c.poll(1) == {"cmd": "stop"}
        c.post_status(rid, "turned", "")                    # the turn finished just before the cancel arrived
        assert c.poll(0.3) == {"cmd": "none"}
    finally:
        s.stop()


def test_panel_has_turn_and_auto(srv):
    code, body = api("GET", "/")
    assert b'id="turn"' in body and b'id="auto"' in body



# === action version (answer_format "master": phase approach / arrived, motions) ==========================

GO_TO_M = {"action": "go_to", "phase": "approach", "motion": "circle", "motion_raw": "circle", "found": True,
           "frame": "base_link", "label": "red box", "x": 0.6, "y": 0.02, "yaw": 0.03, "center": None,
           "center_source": None, "center_odom": None, "distance_m": 1.2, "no_depth": False,
           "goal_odom": [0.6, 0.02, 0.03], "point_px": [320.0, 350.0], "bbox_px": None, "latency_s": 3.5,
           "raw_text": "{...}", "parse_error": None}
REACHED_M = dict(GO_TO_M, action="reached", x=0.1, y=0.0, yaw=0.0)
NONE_M = dict(GO_TO_M, action="none", found=False, x=None, y=None, yaw=None, point_px=None)
SEARCH_M = dict(NONE_M, action="search")
MOTION_M = dict(GO_TO_M, action="do_motion", phase="arrived", x=None, y=None, yaw=None, center=[0.75, 0.01],
                center_source="object", center_odom=[1.2, 0.3], goal_odom=None)
DONE_M = dict(MOTION_M, action="done", motion="none", motion_raw="stop", center=None, center_source=None)
UNSUP_M = dict(MOTION_M, action="unsupported", motion="unsupported", motion_raw="moonwalk", center=None)
NONE_ARR_M = dict(MOTION_M, action="none", motion=None, motion_raw=None, center=None)
TEXT = "Go to the red box and do a circle around it when reached."


class FakeLiveMaster(FakeLive):
    def infer(self, rgb, depth, K, T_base_cam, instruction, T_odom_base=None, phase="approach"):
        res = super().infer(rgb, depth, K, T_base_cam, instruction, T_odom_base)
        self.calls[-1]["phase"] = phase
        return res


def master_with(tmp_path, results, motions=("circle", "star", "snake")):
    live = FakeLiveMaster(results)
    s = VLMServer(lambda: live, str(tmp_path / "runs"), version="action test", master=True, motions=list(motions))
    s.start("127.0.0.1", PORT)
    wait_for(lambda st: st["vlm"] == "ready")
    return s, live, ThorClient(BASE, timeout=5)


def send_frame(c, cmd, echo_phase=True, wait=True):
    """What the robot does with a capture: one frame, with the phase it was asked for. With Auto on, the server
    moves on as soon as the answer is in, so wait=False there."""
    assert cmd["cmd"] == "capture", cmd
    m = meta_for(cmd["req_id"], cmd["instruction"])
    if echo_phase:
        m["phase"] = cmd.get("phase", "approach")
    assert c.post_frame(m, RGB, DEPTH) == {"ok": True}
    return done_state(cmd["req_id"])["current"] if wait else None


def press(rid):
    return api("POST", "/api/drive", {"req_id": rid})


def test_load_deploy_master_folder(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "actions.json").write_text(json.dumps(
        {"circle": ["circle", "orbit"], "star": ["star"], "snake": ["snake", "zigzag"]}))
    (tmp_path / "deploy.json").write_text(json.dumps(
        {"prompt": "prompts/master_action_phase_v1.txt", "models": "configs/models.json", "method": "auto",
         "answer_format": "master", "actions": "configs/actions.json", "reach_m": 0.3}))
    dep = load_deploy(str(tmp_path))
    assert dep["kind"] == "master" and dep["kw"] is None
    assert dep["motions"] == ["circle", "star", "snake"]           # from actions.json, in its order
    assert "master" in dep["name"] and "circle/star/snake" in dep["name"]


def test_point_versions_get_no_phase(srv):
    s, live, c = srv
    code, body = api("POST", "/api/instruct", {"instruction": "Go to the bag."})
    cmd = c.poll(1)
    assert "phase" not in cmd                                       # old robot API unchanged
    send_frame(c, cmd)                                              # FakeLive has no phase argument: no TypeError
    assert state()["current"]["stage"] == "done"


def test_master_full_task_step_by_step(tmp_path):
    s, live, c = master_with(tmp_path, [GO_TO_M, REACHED_M, MOTION_M])
    try:
        api("POST", "/api/instruct", {"instruction": TEXT})
        cap = c.poll(1)
        assert cap["phase"] == "approach"
        cur = send_frame(c, cap)
        assert cur["phase"] == "approach" and cur["action"] == "go_to" and cur["step_kind"] == "drive"
        assert cur["result"]["motion"] == "circle" and cur["result"]["bbox_px"] is None
        assert cur["steps"] == 0 and cur["max_steps"] == MAX_APPROACH_STEPS == 8
        assert c.poll(0.3) == {"cmd": "none"}                       # Auto is off: nothing moves by itself
        assert press(cur["req_id"])[0] == 200
        d = c.poll(1)
        assert d["cmd"] == "drive" and d["goal"]["action"] == "go_to" and d["step"] == 1
        assert d["search_id"] == cur["req_id"] and d["goal"]["x"] == 0.6
        assert press(cur["req_id"])[0] == 409                       # already sent
        c.post_status(cur["req_id"], "driving", "step 1/8")
        assert c.poll(0.3) == {"cmd": "none"}                       # no frame while driving
        c.post_status(cur["req_id"], "arrived", "Nav2 succeeded in 4.0 s")
        cap = c.poll(1)
        assert cap["phase"] == "approach" and cap["instruction"] == TEXT
        cur = send_frame(c, cap)
        assert cur["action"] == "reached" and cur["steps"] == 1 and cur["step_kind"] == "arrive"
        assert press(cur["req_id"])[0] == 200                       # Continue: no motion, the arrived frame
        cap = c.poll(1)
        assert cap["cmd"] == "capture" and cap["phase"] == "arrived"
        cur = send_frame(c, cap)
        assert cur["phase"] == "arrived" and cur["action"] == "do_motion" and cur["step_label"] == "Do circle"
        assert cur["result"]["center"] == [0.75, 0.01] and cur["result"]["center_source"] == "object"
        assert press(cur["req_id"])[0] == 200
        m = c.poll(1)
        assert m["cmd"] == "motion" and m["goal"]["motion"] == "circle" and m["goal"]["center"] == [0.75, 0.01]
        assert m["goal"]["center_source"] == "object" and m["goal"]["phase"] == "arrived"
        c.post_status(cur["req_id"], "moving", "circle waypoint 1/12 reached")
        assert state()["current"]["task_over"] is False
        c.post_status(cur["req_id"], "motion_done", "circle done: 12 waypoints in 61.0 s")
        st = state()["current"]
        assert st["task_over"] is True and st["note"].startswith("DONE") and st["drivable"] is False
        assert c.poll(0.3) == {"cmd": "none"}                       # task finished: idle
        assert [k["phase"] for k in live.calls] == ["approach", "approach", "arrived"]
    finally:
        s.stop()


@pytest.mark.parametrize("res,note", [(DONE_M, "done: the instruction asks for no motion"),
                                      (UNSUP_M, "UNSUPPORTED motion 'moonwalk'")])
def test_master_done_and_unsupported_end_the_task(tmp_path, res, note):
    s, live, c = master_with(tmp_path, res)
    try:
        api("POST", "/api/instruct", {"instruction": TEXT, "phase": "arrived"})
        cur = send_frame(c, c.poll(1))
        assert cur["task_over"] is True and note in cur["note"] and cur["drivable"] is False
        assert press(cur["req_id"])[0] == 409
        api("POST", "/api/auto", {"on": True})
        assert c.poll(0.4) == {"cmd": "none"}
    finally:
        s.stop()


@pytest.mark.parametrize("phase,res", [("approach", NONE_M), ("arrived", NONE_ARR_M)])
def test_master_none_asks_again_in_the_same_phase(tmp_path, phase, res):
    s, live, c = master_with(tmp_path, [res, res])
    try:
        api("POST", "/api/instruct", {"instruction": TEXT, "phase": phase})
        cur = send_frame(c, c.poll(1))
        assert cur["action"] == "none" and cur["step_kind"] == "ask" and cur["step_label"] == "Ask again"
        assert press(cur["req_id"])[0] == 200
        cap = c.poll(1)
        assert cap["cmd"] == "capture" and cap["phase"] == phase and cap["req_id"] != cur["req_id"]
    finally:
        s.stop()


def test_master_motion_not_in_actions_json_is_refused(tmp_path):
    s, live, c = master_with(tmp_path, dict(MOTION_M, motion="spin"))
    try:
        api("POST", "/api/instruct", {"instruction": TEXT, "phase": "arrived"})
        cur = send_frame(c, c.poll(1))
        assert cur["drivable"] is False and "not in actions.json" in cur["why_not"]
    finally:
        s.stop()


def test_master_search_then_go_to(tmp_path):
    s, live, c = master_with(tmp_path, [SEARCH_M, GO_TO_M])
    try:
        api("POST", "/api/instruct", {"instruction": TEXT})
        cur = send_frame(c, c.poll(1))
        assert cur["action"] == "search" and cur["turnable"] is True and cur["drivable"] is False
        assert api("POST", "/api/turn", {"req_id": cur["req_id"]})[0] == 200
        t = c.poll(1)
        assert t["cmd"] == "turn" and t["turn"] == 1
        c.post_status(cur["req_id"], "turned", "turn 1/12: 34 deg")
        cap = c.poll(1)
        assert cap["phase"] == "approach"
        cur = send_frame(c, cap)
        assert cur["turn"] == 1 and cur["action"] == "go_to" and cur["drivable"] is True
    finally:
        s.stop()


def test_master_approach_step_limit(tmp_path):
    s, live, c = master_with(tmp_path, GO_TO_M)
    try:
        api("POST", "/api/instruct", {"instruction": TEXT})
        cap = c.poll(1)
        for i in range(MAX_APPROACH_STEPS):
            cur = send_frame(c, cap)
            assert cur["steps"] == i and press(cur["req_id"])[0] == 200, i
            assert c.poll(1)["step"] == i + 1
            c.post_status(cur["req_id"], "arrived", "")
            cap = c.poll(1)
        cur = send_frame(c, cap)
        assert cur["steps"] == 8 and cur["task_over"] is True
        assert "not reached after 8 approach steps" in cur["note"]
        assert press(cur["req_id"])[0] == 409 and c.poll(0.3) == {"cmd": "none"}
    finally:
        s.stop()


def test_master_auto_runs_the_whole_task(tmp_path):
    s, live, c = master_with(tmp_path, [SEARCH_M, GO_TO_M, REACHED_M, MOTION_M])
    try:
        assert state()["auto"] is False
        api("POST", "/api/auto", {"on": True})
        api("POST", "/api/instruct", {"instruction": TEXT})
        seen = []
        cmd = c.poll(1)
        while cmd["cmd"] != "none":
            seen.append(cmd["cmd"] + ("/" + cmd["phase"] if cmd["cmd"] == "capture" else ""))
            if cmd["cmd"] == "capture":
                send_frame(c, cmd, wait=False)
            elif cmd["cmd"] == "turn":
                c.post_status(cmd["req_id"], "turned", "")
            elif cmd["cmd"] == "drive":
                c.post_status(cmd["req_id"], "arrived", "")
            elif cmd["cmd"] == "motion":
                c.post_status(cmd["req_id"], "motion_done", "circle done")
            cmd = c.poll(2)
        assert seen == ["capture/approach", "turn", "capture/approach", "drive", "capture/approach",
                        "capture/arrived", "motion"]
        assert state()["current"]["task_over"] is True
    finally:
        s.stop()


def test_master_auto_asks_again_at_most_three_times(tmp_path):
    s, live, c = master_with(tmp_path, NONE_M)
    try:
        api("POST", "/api/auto", {"on": True})
        api("POST", "/api/instruct", {"instruction": TEXT})
        n = 0
        cmd = c.poll(1)
        while cmd["cmd"] == "capture":
            n += 1
            send_frame(c, cmd, wait=False)
            cmd = c.poll(2)
        assert n == 1 + MAX_AUTO_ASKS == 4
        assert "Auto waits for the operator" in state()["current"]["note"]
        assert state()["current"]["drivable"] is True               # the operator can still ask again
    finally:
        s.stop()


def test_master_stop_during_motion_ends_task(tmp_path):
    s, live, c = master_with(tmp_path, MOTION_M)
    try:
        api("POST", "/api/auto", {"on": True})
        api("POST", "/api/instruct", {"instruction": TEXT, "phase": "arrived"})
        send_frame(c, c.poll(1), wait=False)
        m = c.poll(2)
        assert m["cmd"] == "motion"
        api("POST", "/api/stop", {})
        assert c.poll(1) == {"cmd": "stop"}
        c.post_status(m["req_id"], "stopped", "star stopped at waypoint 3/10")
        st = state()
        assert st["auto"] is False and st["current"]["task_over"] is True
        assert c.poll(0.3) == {"cmd": "none"}
    finally:
        s.stop()


def test_master_motion_failure_ends_task(tmp_path):
    s, live, c = master_with(tmp_path, MOTION_M)
    try:
        api("POST", "/api/instruct", {"instruction": TEXT, "phase": "arrived"})
        cur = send_frame(c, c.poll(1))
        press(cur["req_id"])
        c.poll(1)
        c.post_status(cur["req_id"], "failed", "circle stopped: Nav2 status 6 at waypoint 4/12")
        st = state()["current"]
        assert st["task_over"] is True and "Nav2 status 6" in st["note"]
    finally:
        s.stop()


def test_master_drive_stopped_no_new_frame(tmp_path):
    s, live, c = master_with(tmp_path, GO_TO_M)
    try:
        api("POST", "/api/instruct", {"instruction": TEXT})
        cur = send_frame(c, c.poll(1))
        press(cur["req_id"])
        c.poll(1)
        api("POST", "/api/stop", {})
        c.poll(1)
        c.post_status(cur["req_id"], "arrived", "")              # it got there just before the cancel
        assert c.poll(0.3) == {"cmd": "none"}
    finally:
        s.stop()


def test_master_phase_comes_from_the_frame(tmp_path):
    s, live, c = master_with(tmp_path, GO_TO_M)
    try:
        api("POST", "/api/instruct", {"instruction": TEXT})
        cmd = c.poll(1)
        send_frame(c, cmd, echo_phase=False)                     # no phase in meta: the one asked for (approach)
        assert live.calls[-1]["phase"] == "approach"
        api("POST", "/api/instruct", {"instruction": TEXT, "phase": "arrived"})
        cmd = c.poll(1)
        send_frame(c, cmd)
        assert live.calls[-1]["phase"] == "arrived"
        assert api("POST", "/api/instruct", {"instruction": TEXT, "phase": "sideways"})[0] == 400
    finally:
        s.stop()


def test_master_answers_logged(tmp_path):
    s, live, c = master_with(tmp_path, [GO_TO_M])
    try:
        api("POST", "/api/instruct", {"instruction": TEXT})
        cur = send_frame(c, c.poll(1))
        logs = [os.path.join(d, "answers.jsonl") for d, _, f in os.walk(str(tmp_path / "runs")) if "answers.jsonl" in f]
        assert len(logs) == 1
        line = json.loads(open(logs[0]).read().splitlines()[-1])
        assert line["req_id"] == cur["req_id"] and line["phase"] == "approach" and line["action"] == "go_to"
        assert line["motion"] == "circle" and line["raw_text"] == "{...}" and line["latency_s"] == 3.5
        assert line["task"] == cur["req_id"] and line["step"] == 0
        vlm = [d for d, _, f in os.walk(str(tmp_path / "runs")) if "vlm.json" in f]
        assert json.load(open(os.path.join(vlm[0], "vlm.json")))["raw_text"] == "{...}"
    finally:
        s.stop()



# --- motion centre when the arrived frame has no depth at the object (box below depth row 400) -------------

REACHED_FP = dict(REACHED_M, object_base=[0.6, 0.3, -0.01], x=0.153, y=0.076, yaw=0.4636)   # floor point 0.67 m away
MOTION_DEFAULT = dict(MOTION_M, center=[0.8, 0.0], center_source="default", object_base=None, no_depth=True)


def run_to_arrived(c, T_reached=None, T_arrived=None):
    api("POST", "/api/instruct", {"instruction": TEXT})
    cap = c.poll(1)
    m = meta_for(cap["req_id"], TEXT)
    m["phase"] = "approach"
    if T_reached is not None:
        m["T_odom_base"] = T_reached
    c.post_frame(m, RGB, DEPTH)
    cur = done_state(cap["req_id"])["current"]
    assert cur["action"] == "reached"
    press(cur["req_id"])
    cap = c.poll(1)
    m = meta_for(cap["req_id"], TEXT)
    m["phase"] = "arrived"
    if T_arrived is not None:
        m["T_odom_base"] = T_arrived
    c.post_frame(m, RGB, DEPTH)
    return done_state(cap["req_id"])["current"]


def test_default_centre_replaced_by_reached_floor_point(tmp_path):
    assert CENTER_BEHIND_FLOOR_M == 0.10
    s, live, c = master_with(tmp_path, [REACHED_FP, MOTION_DEFAULT])
    try:
        cur = run_to_arrived(c)
        r = cur["result"]
        k = (math.hypot(0.6, 0.3) + 0.10) / math.hypot(0.6, 0.3)          # 0.10 m farther along robot -> point
        assert r["center"] == pytest.approx([0.6 * k, 0.3 * k], abs=1e-3)
        assert r["center_source"] == "reached_floor_point"
        assert r["center_vlm"] == [0.8, 0.0] and r["center_source_vlm"] == "default"
        assert cur["drivable"] is True and cur["step_label"] == "Do circle"
        press(cur["req_id"])
        m = c.poll(1)
        assert m["cmd"] == "motion" and m["goal"]["center"] == pytest.approx([0.6 * k, 0.3 * k], abs=1e-3)
        assert m["goal"]["center_source"] == "reached_floor_point"
    finally:
        s.stop()


def test_reached_floor_point_moved_into_the_arrived_frame(tmp_path):
    s, live, c = master_with(tmp_path, [REACHED_FP, MOTION_DEFAULT])
    try:
        T2 = np.eye(4)
        T2[0, 3] = 0.05                                                    # odom drift of 5 cm between the frames
        cur = run_to_arrived(c, np.eye(4).tolist(), T2.tolist())
        k = (math.hypot(0.6, 0.3) + 0.10) / math.hypot(0.6, 0.3)
        assert cur["result"]["center"] == pytest.approx([0.6 * k - 0.05, 0.3 * k], abs=1e-3)
        assert cur["result"]["center_odom"] == pytest.approx([0.6 * k, 0.3 * k], abs=1e-3)
    finally:
        s.stop()


def test_object_centre_kept(tmp_path):
    s, live, c = master_with(tmp_path, [REACHED_FP, MOTION_M])
    try:
        cur = run_to_arrived(c)
        assert cur["result"]["center"] == [0.75, 0.01] and cur["result"]["center_source"] == "object"
    finally:
        s.stop()


def test_default_centre_kept_without_a_reached_answer(tmp_path):
    s, live, c = master_with(tmp_path, MOTION_DEFAULT)
    try:
        api("POST", "/api/instruct", {"instruction": TEXT, "phase": "arrived"})
        cur = send_frame(c, c.poll(1))
        assert cur["result"]["center"] == [0.8, 0.0] and cur["result"]["center_source"] == "default"
    finally:
        s.stop()


def test_fixed_centre_logged_and_vlm_json_unchanged(tmp_path):
    s, live, c = master_with(tmp_path, [REACHED_FP, MOTION_DEFAULT])
    try:
        cur = run_to_arrived(c)
        runs = str(tmp_path / "runs")
        log = [os.path.join(d, "answers.jsonl") for d, _, f in os.walk(runs) if "answers.jsonl" in f][0]
        line = json.loads(open(log).read().splitlines()[-1])
        assert line["center_source"] == "reached_floor_point" and line["center_vlm"] == [0.8, 0.0]
        vj = [os.path.join(d, "vlm.json") for d, _, f in os.walk(runs) if "vlm.json" in f and d.endswith(cur["req_id"])]
        assert json.load(open(vj[0]))["center_source"] == "default"      # the model's own answer, as it came
    finally:
        s.stop()
