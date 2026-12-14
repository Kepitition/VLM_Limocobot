"""Live use on the robot: one frame (RGB + depth + calibration + camera pose) -> a goal relative to the robot.

Stop and go: the robot stands still, sends one frame, gets the goal, drives there with Nav2, stops, repeats.
The goal is in base_link (x forward, y left, metres; yaw in radians), 0.5 m before the object, facing it.
If the robot pose odom -> base_link at the image time is given too, the goal is also returned in odom.

    from vlm.live import LiveVLM
    vlm = LiveVLM()                                      # Qwen3.5-9B, thinking off, prompts/go_to_object_v1.txt
    goal = vlm.infer(rgb, depth, K, T_base_cam, "Go to the chair.")
    # {"action": go_to|search|none, "found", "frame": "base_link", "x", "y", "yaw", "distance_m", "no_depth", ...}

Inputs: rgb 640x480 (PIL image or HxWx3 uint8 array, not cropped); depth 640x400 aligned with the colour image
(uint16 millimetres, or float metres); K = camera_info.k (9 numbers); T_base_cam = the 4x4 pose of
camera_color_optical_frame in base_link (from TF).

Check on a recorded keyframe or a frame saved from the robot (in the container, via docker/run.sh):
    python -m vlm.live --frame-id d07_kf021 --instruction "Go to the bag."
    python -m vlm.live --rgb f.jpg --depth f.png --camera camera.json --instruction "Go to the chair."
    (camera.json: {"K": [...9], "T_base_cam": 4x4[, "T_odom_base": 4x4]})

Action version (master prompt M2, prompts/master_action_phase_v1.txt, answer_format "master"): the robot also
passes its phase. "approach": a floor stop point (method B) -> go_to / search / reached / none, plus "motion",
the motion to do on arrival. "arrived": a point on the object (method A) -> do_motion with "center", or done /
unsupported / none. See master_goal_from_answer. Build it from a deploy folder: LiveVLM.from_deploy(folder).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from vlm.actions import actions_slot_text, load_actions, map_action
from vlm.coords import point_to_pixels, to_pixels
from vlm.geometry import apply, fit_floor_plane
from vlm.locate import locate_record
from vlm.parse import ParseError, parse_master_answer, parse_point_answer, split_thinking
from vlm.run_grounding import render_prompt

DEFAULT_PROMPT = "prompts/go_to_object_v1.txt"
PHASES = ("approach", "arrived")


def depth_to_mm(depth) -> np.ndarray:
    """uint16 millimetres as they are; float metres (e.g. 32FC1) -> uint16 mm, NaN/inf -> 0 (no depth)."""
    d = np.asarray(depth)
    if np.issubdtype(d.dtype, np.floating):
        mm = np.nan_to_num(d * 1000.0, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(np.round(mm), 0, 65535).astype(np.uint16)
    return d


def goal_from_answer(raw_text: str, depth, K, T_base_cam, T_odom_base=None, coord_mode: str = "norm1000",
                     image_wh=(640, 480), model_wh=None, depth_offset_uv=(0, 0), method: str = "A") -> dict:
    """The model's answer text -> the goal, 0.5 m before the point, facing it.
    method A: the point is on the object (depth at the point). method B: the point is on the floor in front of
    the object (prompt B / go_to_object_search_v4): depth at the point, else the per-frame floor plane."""
    _, answer = split_thinking(raw_text)
    try:
        parsed, parse_error = parse_point_answer(answer), None
    except ParseError as e:
        parsed, parse_error = None, str(e)
    found = bool(parsed and parsed["found"])
    wh, mwh = tuple(image_wh), (tuple(model_wh) if model_wh else None)
    point_px = point_to_pixels(parsed["point"], coord_mode, wh, mwh) if found else None
    bbox_px = to_pixels(parsed["bbox"], coord_mode, wh, mwh) if (found and parsed["bbox"]) else None
    rec = {"item_id": "live", "image": "live.jpg", "seed": 0, "parsed": parsed, "point_px": point_px,
           "bbox_px": bbox_px, "avoid_px": []}
    frame = {"frame_id": "live", "K": list(np.asarray(K, dtype=float).reshape(-1)), "T_base_cam": T_base_cam,
             "T_odom_base": T_odom_base, "depth_offset_uv": list(depth_offset_uv)}
    depth_mm = depth_to_mm(depth)
    plane = fit_floor_plane(depth_mm, frame["K"]) if method == "B" else None
    loc = locate_record(rec, frame, depth_mm, method, plane)
    stop, obj = loc["stop_base"], loc["p_base"]
    # What the robot should do: go_to (found, with depth), search (the model says it is not in view: turn and
    # look again), none (unreadable, or found but no depth at the point: don't move).
    action = "go_to" if (found and stop) else ("search" if (parsed is not None and not found) else "none")
    return {"action": action, "found": found, "frame": "base_link", "label": (parsed or {}).get("label"),
            "x": stop[0] if stop else None, "y": stop[1] if stop else None, "yaw": stop[2] if stop else None,
            "distance_m": round(math.hypot(obj[0], obj[1]), 3) if obj else None, "object_base": obj,
            "no_depth": loc["no_depth"], "depth_m": loc["depth_m"], "depth_source": loc["depth_source"],
            "method": method, "goal_odom": loc["stop_odom"],
            "point_px": point_px, "bbox_px": bbox_px, "parse_error": parse_error}


def master_goal_from_answer(raw_text: str, depth, K, T_base_cam, phase: str, actions: dict, T_odom_base=None,
                            coord_mode: str = "norm1000", image_wh=(640, 480), model_wh=None,
                            depth_offset_uv=(0, 0), reach_m: float = 0.3,
                            default_center_ahead_m: float = 0.8) -> dict:
    """Master prompt M2 answer -> what the robot should do in this phase.

    approach (method B, floor stop point; the goal is 0.5 m before it, facing it):
      go_to   found with a position, farther than reach_m: drive to x, y, yaw (base_link), then send a new frame
      reached found, and the goal is within reach_m: don't drive; send the next frame with phase "arrived"
      search  the model says the object is not in view: turn and send a new frame
      none    unreadable, or found without a position: don't move, ask again
      "motion" is the motion the model reads from the instruction (circle/star/snake/none/unsupported);
      informative only, the robot does the one from the "arrived" answer.
    arrived (method A, a point on the object = the centre of the motion; no drive goal):
      do_motion  "motion" is one of the robot's actions; do it around "center" [x, y] (base_link).
                 center_source "object" (depth at the object point) or "default" (object not found or no
                 depth: default_center_ahead_m straight ahead)
      done       the instruction asks for no motion
      unsupported the instruction asks for a motion the robot can't do: report it and stop
      none       unreadable: ask again"""
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
    method = "B" if phase == "approach" else "A"
    _, answer = split_thinking(raw_text)
    try:
        parsed, parse_error = parse_master_answer(answer), None
    except ParseError as e:
        parsed, parse_error = None, str(e)
    found = bool(parsed and parsed["found"])
    wh, mwh = tuple(image_wh), (tuple(model_wh) if model_wh else None)
    point_px = point_to_pixels(parsed["point"], coord_mode, wh, mwh) if found else None
    rec = {"item_id": "live", "image": "live.jpg", "seed": 0, "parsed": parsed, "point_px": point_px,
           "bbox_px": None, "avoid_px": []}
    frame = {"frame_id": "live", "K": list(np.asarray(K, dtype=float).reshape(-1)), "T_base_cam": T_base_cam,
             "T_odom_base": T_odom_base, "depth_offset_uv": list(depth_offset_uv)}
    depth_mm = depth_to_mm(depth)
    plane = fit_floor_plane(depth_mm, frame["K"]) if method == "B" else None
    loc = locate_record(rec, frame, depth_mm, method, plane)
    stop, obj = loc["stop_base"], loc["p_base"]
    motion_raw = parsed["arrival_raw"] if parsed else None
    motion = map_action(motion_raw, actions) if parsed else None
    x = y = yaw = center = center_odom = center_source = goal_odom = None
    if phase == "approach":
        if parsed is None:
            action = "none"
        elif not found:
            action = "search"
        elif stop is None:
            action = "none"
        else:
            x, y, yaw, goal_odom = stop[0], stop[1], stop[2], loc["stop_odom"]
            action = "reached" if math.hypot(x, y) <= reach_m else "go_to"
    else:
        if parsed is None:
            action = "none"
        elif motion == "none":
            action = "done"
        elif motion == "unsupported":
            action = "unsupported"
        else:
            action = "do_motion"
            if obj:
                center, center_source = [round(obj[0], 3), round(obj[1], 3)], "object"
            else:
                center, center_source = [float(default_center_ahead_m), 0.0], "default"
            if T_odom_base is not None:
                c = apply(np.asarray(T_odom_base, dtype=float), [center[0], center[1], 0.0])
                center_odom = [round(float(c[0]), 3), round(float(c[1]), 3)]
    return {"action": action, "phase": phase, "motion": motion, "motion_raw": motion_raw, "found": found,
            "frame": "base_link", "label": (parsed or {}).get("label"), "x": x, "y": y, "yaw": yaw,
            "center": center, "center_source": center_source, "center_odom": center_odom,
            "distance_m": round(math.hypot(obj[0], obj[1]), 3) if obj else None, "object_base": obj,
            "no_depth": loc["no_depth"], "depth_m": loc["depth_m"], "depth_source": loc["depth_source"],
            "method": method, "goal_odom": goal_odom, "point_px": point_px, "bbox_px": None,
            "parse_error": parse_error}


class LiveVLM:
    """Loads the model once; infer() handles one frame (thinking off, seed 0, the model card settings)."""

    def __init__(self, model_key: str = "qwen3.5-9b", prompt_path: str = DEFAULT_PROMPT,
                 models_path: str = "configs/models.json", engine=None, method: str = "A",
                 answer_format: str = "point", actions_path: str = "configs/actions.json", reach_m: float = 0.3,
                 default_center_ahead_m: float = 0.8):
        if answer_format not in ("point", "master"):
            raise ValueError(f"answer_format must be point or master, got {answer_format!r}")
        entry = json.loads(Path(models_path).read_text(encoding="utf-8"))[model_key]
        self.hf_id, self.coord_mode, self.method = entry["hf_id"], entry["coord_mode"], method
        self.gen = entry["gen"]["nothink"]
        self.prompt = Path(prompt_path).read_text(encoding="utf-8")
        self.prompt_sha256 = hashlib.sha256(Path(prompt_path).read_bytes()).hexdigest()
        self.answer_format, self.reach_m, self.default_center_ahead_m = answer_format, reach_m, default_center_ahead_m
        self.actions = self.actions_sha256 = None
        if answer_format == "master":
            self.actions = load_actions(actions_path)
            self.actions_sha256 = hashlib.sha256(Path(actions_path).read_bytes()).hexdigest()
        if engine is None:
            from vlm.engine_hf import HFEngine
            engine = HFEngine(self.hf_id)
        self.engine = engine

    @classmethod
    def from_deploy(cls, deploy_dir=".", engine=None) -> "LiveVLM":
        """Build from a frozen deploy folder's deploy.json (paths in it are relative to the folder).
        Keys: prompt, models, method[, answer_format, actions, reach_m, default_center_ahead_m]."""
        d = Path(deploy_dir)
        cfg = json.loads((d / "deploy.json").read_text(encoding="utf-8"))
        kw = {"prompt_path": str(d / cfg["prompt"]), "models_path": str(d / cfg.get("models", "configs/models.json")),
              "method": cfg.get("method", "A"), "answer_format": cfg.get("answer_format", "point"), "engine": engine}
        if "actions" in cfg:
            kw["actions_path"] = str(d / cfg["actions"])
        for key in ("reach_m", "default_center_ahead_m", "model_key"):
            if key in cfg:
                kw[key] = cfg[key]
        return cls(**kw)

    def infer(self, rgb, depth, K, T_base_cam, instruction: str, T_odom_base=None, seed: int = 0,
              depth_offset_uv=(0, 0), phase: str = "approach") -> dict:
        """phase ("approach" / "arrived") is used by the master format only; the point format ignores it."""
        from PIL import Image
        image = rgb if isinstance(rgb, Image.Image) else Image.fromarray(np.asarray(rgb, dtype=np.uint8))
        image = image.convert("RGB")
        if self.answer_format == "master":
            if phase not in PHASES:
                raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
            user = render_prompt(self.prompt, instruction, {"phase": phase, "actions": actions_slot_text(self.actions)})
        else:
            user = render_prompt(self.prompt, instruction)
        g = self.engine.generate(image, None, user, False, self.gen, seed)
        if self.answer_format == "master":
            goal = master_goal_from_answer(g["raw_text"], depth, K, T_base_cam, phase, self.actions, T_odom_base,
                                           self.coord_mode, image.size, g.get("model_image_wh"), depth_offset_uv,
                                           self.reach_m, self.default_center_ahead_m)
            goal["actions_sha256"] = self.actions_sha256
        else:
            goal = goal_from_answer(g["raw_text"], depth, K, T_base_cam, T_odom_base, self.coord_mode,
                                    image.size, g.get("model_image_wh"), depth_offset_uv, self.method)
        goal.update(instruction=instruction, latency_s=g["latency_s"], n_output_tokens=g["n_output_tokens"],
                    finish_reason=g["finish_reason"], raw_text=g["raw_text"], model=self.hf_id,
                    prompt_sha256=self.prompt_sha256)
        return goal


def main(argv=None) -> int:
    from PIL import Image
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--frame-id", help="a recorded keyframe from --frames (e.g. d07_kf021)")
    ap.add_argument("--frames", default="data/bags_v2/frames.jsonl")
    ap.add_argument("--data-root", default="data/bags_v2")
    ap.add_argument("--rgb"), ap.add_argument("--depth"), ap.add_argument("--camera")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--models", default="configs/models.json")
    ap.add_argument("--method", default="A", choices=("A", "B"),
                    help="A: the point is on the object; B: on the floor in front of it (floor-plane fallback)")
    ap.add_argument("--deploy", help="a deploy folder: take prompt, models, method, format and actions from "
                                     "its deploy.json (overrides --prompt/--models/--method)")
    ap.add_argument("--phase", default="approach", choices=PHASES, help="master format only")
    args = ap.parse_args(argv)
    if args.frame_id:
        frames = {json.loads(l)["frame_id"]: json.loads(l) for l in open(args.frames, encoding="utf-8") if l.strip()}
        f = frames[args.frame_id]
        rgb_path, depth_path = Path(args.data_root) / "images" / f["image"], Path(args.data_root) / f["depth"]
        cam = {"K": f["K"], "T_base_cam": f["T_base_cam"], "T_odom_base": f.get("T_odom_base")}
    elif args.rgb and args.depth and args.camera:
        rgb_path, depth_path = Path(args.rgb), Path(args.depth)
        cam = json.loads(Path(args.camera).read_text(encoding="utf-8"))
    else:
        ap.error("give --frame-id, or --rgb, --depth and --camera")
    if args.deploy:
        vlm = LiveVLM.from_deploy(args.deploy)
    else:
        vlm = LiveVLM(prompt_path=args.prompt, models_path=args.models, method=args.method)
    with Image.open(rgb_path) as im, Image.open(depth_path) as dm:
        goal = vlm.infer(im.convert("RGB"), np.array(dm), cam["K"], cam["T_base_cam"], args.instruction,
                         T_odom_base=cam.get("T_odom_base"), phase=args.phase)
    print(json.dumps(goal, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
