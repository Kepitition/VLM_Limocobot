"""Grounding runner: every (manifest item, seed) -> one JSON line in runs/<model>_<mode>/<ts>/results.jsonl.

Usage (inside the container, via docker/run.sh):
  python -m vlm.run_grounding --model qwen3.5-9b --mode nothink --seeds 0 1 2 \
      --manifest data/manifest.jsonl --prompt prompts/grounding_v1.txt --out runs \
      [--images data/images] [--limit N] [--resume RUN_DIR]

The helpers above main() are pure Python (host pytest); torch is imported only inside main().
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from vlm.coords import point_to_pixels, to_pixels
import re

from vlm.parse import (
    THINK_CLOSE, THINK_OPEN, ParseError, parse_answer, parse_master_answer, parse_path_answer, parse_point_answer,
    parse_supervisor_answer, split_thinking,
)
from vlm.actions import actions_alias_slot_text, actions_slot_text, load_actions, map_action

RECORD_KEYS = (
    "run_id", "item_id", "image", "instruction", "category", "model", "mode", "seed", "prompt_version",
    "raw_text", "thinking_text", "answer_text", "parsed", "parse_error", "bbox_px", "finish_reason",
    "n_input_tokens", "n_output_tokens", "latency_s", "model_image_wh", "image_wh", "timestamp",
)
POINT_KEYS_EXTRA = ("point_px", "avoid_px")      # added after RECORD_KEYS in --answer-format point
FORMAT_EXTRA = {"box": (), "point": POINT_KEYS_EXTRA, "supervisor": POINT_KEYS_EXTRA + ("action",),
                "path": POINT_KEYS_EXTRA + ("path_px",),
                "master": POINT_KEYS_EXTRA + ("arrival_raw", "robot_action", "point_kind")}
ANSWER_FORMATS = tuple(FORMAT_EXTRA)
PARSERS = {"box": parse_answer, "point": parse_point_answer, "supervisor": parse_supervisor_answer,
           "path": parse_path_answer, "master": parse_master_answer}
_UNFILLED = re.compile(r"\{[a-z_]+\}")
MODES = ("think", "nothink")
IMAGE_LABELS = ["Previous frame (1 s earlier):", "Current frame (answer about this one):"]
PLACEHOLDER = "{instruction}"


class ResumeError(RuntimeError):
    """--resume was given a run whose model, mode, prompt or manifest differ from this call."""


# ---------------------------------------------------------------- pure helpers

def load_done(results_path: str) -> set[tuple[str, int]]:
    """(item_id, seed) pairs already in results.jsonl. Broken lines (an interrupted write) are skipped."""
    p = Path(results_path)
    if not p.is_file():
        return set()
    done = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict) and "item_id" in rec and "seed" in rec:
            done.add((rec["item_id"], int(rec["seed"])))
    return done


def ensure_trailing_newline(path: str) -> None:
    """If the file exists and doesn't end with a newline (half-written last line), add one,
    so the next record starts on its own line."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return
    with open(p, "rb") as f:
        f.seek(-1, os.SEEK_END)
        last = f.read(1)
    if last != b"\n":
        with open(p, "ab") as f:
            f.write(b"\n")


def render_prompt(template: str, instruction: str, fields: dict | None = None) -> str:
    """Put the instruction (and any extra fields, e.g. {motion}) into the prompt template. Plain replace,
    so JSON braces stay as they are; a {name} placeholder left unfilled is an error."""
    if PLACEHOLDER not in template:
        raise ValueError(f"prompt template has no {PLACEHOLDER} placeholder")
    out = template.replace(PLACEHOLDER, instruction)
    for name, value in (fields or {}).items():
        out = out.replace("{" + name + "}", str(value))
    left = _UNFILLED.findall(out)
    if left:
        raise ValueError(f"prompt placeholders left unfilled: {sorted(set(left))}")
    return out


def prompt_fields_for(item: dict, template: str, actions: dict | None) -> dict:
    """The item's own prompt fields (e.g. {phase}), plus {actions} from configs/actions.json if the template has it."""
    fields = dict(item.get("prompt_fields") or {})
    if "{actions}" in template and actions is not None:
        fields["actions"] = actions_slot_text(actions)
    if "{actions_aliases}" in template and actions is not None:
        fields["actions_aliases"] = actions_alias_slot_text(actions)
    return fields


def select_gen(entry: dict, mode: str) -> dict:
    """The models.json generation settings for this mode; refuses think for a model without thinking."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "think" and not entry.get("supports_think"):
        raise ValueError("this model has no thinking mode; use --mode nothink")
    return entry["gen"][mode]


def check_resume(cfg: dict, model_key: str, mode: str, prompt_sha256: str, manifest_sha256: str,
                 answer_format: str = "box") -> None:
    """Refuse to append to a run that was started with other settings (runs from before
    --answer-format have no key and count as "box")."""
    want = {"model_key": model_key, "mode": mode, "prompt_sha256": prompt_sha256,
            "manifest_sha256": manifest_sha256, "answer_format": answer_format}
    have = dict(cfg, answer_format=cfg.get("answer_format", "box"))
    diff = [f"{k}: run has {have.get(k)!r}, this call has {v!r}" for k, v in want.items() if have.get(k) != v]
    if diff:
        raise ResumeError("cannot resume, settings differ: " + "; ".join(diff))


def build_record(item: dict, seed: int, gen_result: dict, coord_mode: str, image_wh, meta: dict) -> dict:
    """One results.jsonl record from one generation.

    meta: run_id, model, mode, prompt_version, and optionally answer_format: "box" (the default; the pilot's
    keys exactly), "point" (+ point_px, avoid_px), "supervisor" (+ action) or "path" (+ path_px).
    """
    fmt = meta.get("answer_format", "box")
    point_format = fmt != "box"
    raw = gen_result["raw_text"]
    if (meta["mode"] == "think" and gen_result["finish_reason"] == "length"
            and THINK_OPEN not in raw and THINK_CLOSE not in raw):
        # The template opened <think> in the prompt and the limit hit before </think>: all of it is thinking.
        thinking, answer = raw.strip(), ""
    else:
        thinking, answer = split_thinking(raw)
    try:
        parsed, parse_error = PARSERS[fmt](answer), None
    except ParseError as e:
        parsed, parse_error = None, str(e)
    model_wh = gen_result.get("model_image_wh")
    wh, mwh = tuple(image_wh), (tuple(model_wh) if model_wh else None)
    box_px = lambda b: to_pixels(b, coord_mode, wh, mwh) if b is not None else None
    pt_px = lambda p: point_to_pixels(p, coord_mode, wh, mwh) if p is not None else None
    found = parsed is not None and parsed["found"]
    bbox_px = box_px(parsed["bbox"]) if found else None
    rec = {
        "run_id": meta["run_id"], "item_id": item["item_id"], "image": item["image"],
        "instruction": item["instruction"], "category": item["category"],
        "model": meta["model"], "mode": meta["mode"], "seed": seed, "prompt_version": meta["prompt_version"],
        "raw_text": raw, "thinking_text": thinking, "answer_text": answer,
        "parsed": parsed, "parse_error": parse_error, "bbox_px": bbox_px,
        "finish_reason": gen_result["finish_reason"],
        "n_input_tokens": gen_result["n_input_tokens"], "n_output_tokens": gen_result["n_output_tokens"],
        "latency_s": gen_result["latency_s"],
        "model_image_wh": list(model_wh) if model_wh else None, "image_wh": list(image_wh),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if point_format:
        rec["point_px"] = pt_px(parsed["point"]) if found else None
        rec["avoid_px"] = [{"label": a["label"], "point_px": pt_px(a["point"]), "bbox_px": box_px(a["bbox"])}
                           for a in (parsed or {}).get("avoid", [])]
    if fmt == "supervisor":
        rec["action"] = parsed["action"] if parsed is not None else None
    if fmt == "path":
        rec["path_px"] = [pt_px(p) for p in parsed["path"]] if (found and parsed.get("path")) else None
    if fmt == "master":
        # The motion is mapped with configs/actions.json; "arrived" items point at the object, others at the floor.
        rec["arrival_raw"] = parsed["arrival_raw"] if parsed is not None else None
        rec["robot_action"] = map_action(rec["arrival_raw"], meta.get("actions") or {}) if parsed is not None else None
        arrived = (item.get("prompt_fields") or {}).get("phase") == "arrived"
        rec["point_kind"] = "object" if (arrived or meta.get("point_on") == "object") else "floor"
    assert tuple(rec) == RECORD_KEYS + FORMAT_EXTRA[fmt]
    return rec


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_info(repo: Path) -> dict:
    """The laptop commit the Thor copy came from (SYNC_INFO.json, written by tools/sync_to_thor.sh)."""
    sync = repo / "SYNC_INFO.json"
    if sync.is_file():
        info = json.loads(sync.read_text(encoding="utf-8"))
        info["source"] = "SYNC_INFO.json"
        return info
    return {"commit": "unknown", "source": "none (no SYNC_INFO.json)"}


def read_manifest(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------- main (needs torch)

def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="key in configs/models.json")
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--seeds", required=True, type=int, nargs="+")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--images", default="data/images")
    ap.add_argument("--limit", type=int, default=None, help="only the first N manifest items")
    ap.add_argument("--resume", default=None, metavar="RUN_DIR", help="append to this run, skipping done pairs")
    ap.add_argument("--models", default="configs/models.json")
    ap.add_argument("--point-on", default="floor", choices=("floor", "object"),
                    help="master format: where the prompt asks for point_2d (arrived items are always on the object)")
    ap.add_argument("--actions", default="configs/actions.json",
                    help="robot actions and aliases: fills a prompt's {actions} slot and maps master answers")
    ap.add_argument("--answer-format", default="box", choices=ANSWER_FORMATS,
                    help="box: the pilot's bbox answers; point: point_2d answers (+ bbox, avoid list); "
                         "supervisor: an action + point; path: a path_2d of floor points. Items with a "
                         "prev_image get two images (previous keyframe, then this one)")
    return ap.parse_args(argv)


def _versions() -> dict:
    import accelerate
    import PIL
    import torch
    import torchvision
    import transformers
    return {
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "transformers": transformers.__version__,
        "accelerate": accelerate.__version__, "pillow": PIL.__version__, "torchvision": torchvision.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "platform": platform.platform(),
    }


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv=None) -> int:
    args = parse_args(argv)
    repo = Path.cwd()
    models = json.loads(Path(args.models).read_text(encoding="utf-8"))
    if args.model not in models:
        sys.exit(f"unknown model {args.model!r}; known: {sorted(models)}")
    entry = models[args.model]
    try:
        gen = select_gen(entry, args.mode)
    except ValueError as e:
        sys.exit(f"{args.model}: {e}")
    think = args.mode == "think"

    prompt_path = Path(args.prompt)
    prompt_text = prompt_path.read_text(encoding="utf-8")
    prompt_sha, manifest_sha = sha256_file(prompt_path), sha256_file(args.manifest)
    items = read_manifest(args.manifest)
    if args.limit:
        items = items[:args.limit]
    images_dir = Path(args.images)
    actions = load_actions(args.actions) if Path(args.actions).is_file() else None
    now = datetime.now()

    if args.resume:
        run_dir = Path(args.resume)
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        check_resume(config, args.model, args.mode, prompt_sha, manifest_sha, args.answer_format)
        config.setdefault("resumes", []).append({
            "at": now.isoformat(timespec="seconds"), "argv": sys.argv, "seeds": args.seeds,
            "git": git_info(repo), "image_tag": os.environ.get("VLA_IMAGE")})
    else:
        ts = now.strftime("%Y%m%d_%H%M%S")
        run_dir = Path(args.out) / f"{args.model}_{args.mode}" / ts
        run_dir.mkdir(parents=True, exist_ok=False)
        config = {
            "run_id": f"{args.model}_{args.mode}_{ts}", "created": now.isoformat(timespec="seconds"),
            "model_key": args.model, "model": entry, "mode": args.mode, "gen": gen, "seeds": args.seeds,
            "coord_mode": entry["coord_mode"], "dtype": "bfloat16", "attn_implementation": "sdpa",
            "prompt_path": str(prompt_path), "prompt_version": prompt_path.stem, "prompt_sha256": prompt_sha,
            "manifest_path": str(args.manifest), "manifest_sha256": manifest_sha, "n_items": len(items),
            "limit": args.limit, "images_dir": str(images_dir), "answer_format": args.answer_format,
            "actions_path": args.actions if actions is not None else None,
            "actions_sha256": sha256_file(args.actions) if actions is not None else None, "actions": actions,
            "image_tag": os.environ.get("VLA_IMAGE"), "git": git_info(repo), "argv": sys.argv,
            "versions": _versions(),
        }
    _write_json(run_dir / "config.json", config)

    log_path = run_dir / "run.log"

    def log(msg: str) -> None:
        line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    results_path = run_dir / "results.jsonl"
    done = load_done(str(results_path))
    todo = [(it, s) for it in items for s in args.seeds if (it["item_id"], s) not in done]
    log(f"run dir {run_dir}; {len(todo)} answers to run, {len(done)} already done")
    if not todo:
        return 0

    from PIL import Image
    from vlm.engine_hf import HFEngine

    t_load = time.perf_counter()
    engine = HFEngine(entry["hf_id"])
    load_s = round(time.perf_counter() - t_load, 1)
    log(f"loaded {entry['hf_id']} in {load_s}s")
    if "example_prompt_text" not in config:
        config["model_load_s"] = load_s
        config["stop_token_ids"] = engine.stop_ids
        first = items[0]
        config["example_prompt_text"] = engine.render(
            None, render_prompt(prompt_text, first["instruction"], prompt_fields_for(first, prompt_text, actions)), think,
            n_images=2 if first.get("prev_image") else 1, image_labels=IMAGE_LABELS if first.get("prev_image") else None)
        _write_json(run_dir / "config.json", config)

    meta = {"run_id": config["run_id"], "model": args.model, "mode": args.mode,
            "prompt_version": config["prompt_version"], "answer_format": args.answer_format, "actions": actions,
            "point_on": args.point_on}
    ensure_trailing_newline(str(results_path))
    t_run = time.perf_counter()
    with open(results_path, "a", encoding="utf-8") as f:
        for k, (item, seed) in enumerate(todo, 1):
            with Image.open(images_dir / item["image"]) as im:
                image = im.convert("RGB")
            user = render_prompt(prompt_text, item["instruction"], prompt_fields_for(item, prompt_text, actions))
            if item.get("prev_image"):                # two images: the previous keyframe, then this one
                with Image.open(images_dir / item["prev_image"]) as im:
                    prev = im.convert("RGB")
                g = engine.generate([prev, image], None, user, think, gen, seed, image_labels=IMAGE_LABELS)
            else:
                g = engine.generate(image, None, user, think, gen, seed)
            rec = build_record(item, seed, g, entry["coord_mode"], image.size, meta)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            outcome = (f"parse_error={rec['parse_error'][:80]!r}" if rec["parsed"] is None
                       else f"found={rec['parsed']['found']} bbox_px={rec['bbox_px']}"
                       + (f" point_px={rec['point_px']} avoid={len(rec['avoid_px'])}" if "point_px" in rec else "")
                       + (f" action={rec['action']}" if "action" in rec else "")
                       + (f" path={len(rec['path_px'] or [])}pts" if "path_px" in rec else "")
                       + (f" on_arrival={rec['robot_action']} ({rec['arrival_raw']!r})" if "robot_action" in rec else ""))
            log(f"[{k}/{len(todo)}] {item['item_id']} seed {seed}: {rec['finish_reason']}, "
                f"{rec['n_output_tokens']} tokens, {rec['latency_s']}s, {outcome}")
    log(f"done: {len(todo)} answers in {time.perf_counter() - t_run:.1f}s -> {results_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
