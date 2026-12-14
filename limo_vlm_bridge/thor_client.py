"""HTTP client for the Thor server (ROBOT_API.md, robot-api-1). The robot only makes requests."""
import json
import time
from typing import Optional

import requests

API = "robot-api-1"


class ThorUnavailable(Exception):
    """The Thor server could not be reached or answered with an error."""


class ThorClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8765", timeout: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def _call(self, method: str, path: str, timeout: float, **kw) -> dict:
        try:
            r = self.session.request(method, self.base_url + path, timeout=timeout, **kw)
        except requests.RequestException as e:
            raise ThorUnavailable("%s %s: %s" % (method, path, e))
        if r.status_code != 200:
            raise ThorUnavailable("%s %s: HTTP %d %s" % (method, path, r.status_code, r.text[:200]))
        try:
            return r.json()
        except ValueError:
            raise ThorUnavailable("%s %s: answer is not JSON: %r" % (method, path, r.text[:200]))

    def poll(self, wait: float = 20) -> dict:
        """Long poll: returns {"cmd": "none" | "capture" | "drive" | "stop", ...}."""
        return self._call("GET", "/robot/poll", wait + self.timeout, params={"wait": wait})

    def post_frame(self, meta: dict, rgb_png: bytes, depth_png: bytes) -> dict:
        files = {
            "meta": ("meta.json", json.dumps(meta), "application/json"),
            "rgb": ("rgb.png", rgb_png, "image/png"),
            "depth": ("depth.png", depth_png, "image/png"),
        }
        return self._call("POST", "/robot/frame", self.timeout + 20, files=files)

    def post_status(self, req_id: Optional[str], state: str, detail: str = "") -> dict:
        body = {"req_id": req_id, "state": state, "detail": detail, "t": time.time()}
        return self._call("POST", "/robot/status", self.timeout, json=body)
