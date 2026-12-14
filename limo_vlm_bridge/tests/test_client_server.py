import json
import os
import sys
import time

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bridge_core import encode_png  # noqa: E402
from fake_server import FakeServer  # noqa: E402
from thor_client import ThorClient, ThorUnavailable  # noqa: E402

PORT = 18765


@pytest.fixture
def pair(tmp_path):
    s = FakeServer(port=PORT, out_dir=str(tmp_path / "fake_runs"))
    s.start()
    try:
        yield s, ThorClient("http://127.0.0.1:%d" % PORT, timeout=5)
    finally:
        s.stop()


def test_poll_returns_queued_capture(pair):
    s, c = pair
    s.make_capture("Go to the bag.")
    assert c.poll(1) == {"cmd": "capture", "req_id": "r1", "instruction": "Go to the bag.", "phase": "approach"}


def test_free_text_instruction_passes_through(pair):
    s, c = pair
    text = "Go to the water bottle next to the red chair, please."
    s.make_capture(text)
    assert c.poll(1)["instruction"] == text


def test_poll_times_out_with_none(pair):
    s, c = pair
    t0 = time.time()
    assert c.poll(1) == {"cmd": "none"}
    assert 0.9 <= time.time() - t0 < 3


def test_poll_wakes_up_when_command_arrives(pair):
    s, c = pair
    import threading
    threading.Timer(0.5, lambda: s.make_capture("Go to the chair.")).start()
    t0 = time.time()
    assert c.poll(5)["cmd"] == "capture"
    assert time.time() - t0 < 2


def test_command_delivered_once(pair):
    s, c = pair
    s.make_capture("Go to the bag.")
    c.poll(1)
    assert c.poll(1) == {"cmd": "none"}


def test_stop_jumps_queue(pair):
    s, c = pair
    s.make_capture("Go to the bag.")
    s.queue({"cmd": "stop"})
    assert c.poll(1) == {"cmd": "stop"}
    assert c.poll(1)["cmd"] == "capture"


def test_make_drive_uses_last_capture(pair):
    s, c = pair
    s.make_capture("Go to the bag.")
    c.poll(1)
    s.make_drive(0.5, 0.0, 0.0)
    cmd = c.poll(1)
    assert cmd["cmd"] == "drive" and cmd["req_id"] == "r1"
    assert cmd["goal"]["x"] == 0.5 and cmd["goal"]["found"] is True and cmd["goal"]["no_depth"] is False


def test_make_turn_uses_last_capture(pair):
    s, c = pair
    s.make_capture("Go to the bag.")
    c.poll(1)
    s.make_turn()
    cmd = c.poll(1)
    assert cmd["cmd"] == "turn" and cmd["req_id"] == "r1" and cmd["goal"]["action"] == "search"
    assert cmd["search_id"] == s.search_id and cmd["turn"] == 1


def test_capture_carries_phase(pair):
    s, c = pair
    s.make_capture("Go to the red box and do a circle around it.")
    assert c.poll(1)["phase"] == "approach"
    s.make_capture("Go to the red box and do a circle around it.", "arrived")
    assert c.poll(1)["phase"] == "arrived"


def test_make_motion_uses_last_capture(pair):
    s, c = pair
    s.make_capture("Go to the bag and do a star.", "arrived")
    c.poll(1)
    s.make_motion("star", 0.75, 0.1)
    cmd = c.poll(1)
    assert cmd["cmd"] == "motion" and cmd["req_id"] == "r1"
    assert cmd["goal"]["action"] == "do_motion" and cmd["goal"]["motion"] == "star"
    assert cmd["goal"]["center"] == [0.75, 0.1]


def test_post_frame_saved(pair, tmp_path):
    s, c = pair
    rgb = np.zeros((480, 640, 3), np.uint8)
    rgb[:, :, 0] = 200
    depth = np.full((400, 640), 1234, np.uint16)
    meta = {"req_id": "r1", "instruction": "Go to the bag.", "K": [1, 0, 0, 0, 1, 0, 0, 0, 1],
            "T_base_cam": np.eye(4).tolist(), "T_odom_base": np.eye(4).tolist(), "api": "robot-api-1"}
    assert c.post_frame(meta, encode_png(rgb), encode_png(depth)) == {"ok": True}
    d = tmp_path / "fake_runs" / "r1"
    assert json.loads((d / "meta.json").read_text()) == meta
    back_d = cv2.imread(str(d / "depth.png"), cv2.IMREAD_UNCHANGED)
    assert back_d.dtype == np.uint16 and back_d.shape == (400, 640) and back_d[0, 0] == 1234
    back_rgb = cv2.cvtColor(cv2.imread(str(d / "rgb.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
    assert back_rgb.shape == (480, 640, 3) and tuple(back_rgb[0, 0]) == (200, 0, 0)
    assert s.frames[-1] == meta


def test_post_status_recorded(pair):
    s, c = pair
    assert c.post_status("r1", "driving", "goal odom (1, 2, 0)") == {"ok": True}
    assert s.statuses[-1]["state"] == "driving" and s.statuses[-1]["req_id"] == "r1"


def test_unavailable_raises():
    with pytest.raises(ThorUnavailable):
        ThorClient("http://127.0.0.1:1", timeout=1).poll(1)
