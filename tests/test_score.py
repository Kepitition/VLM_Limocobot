"""Tests for eval.score and eval.overlay (task E1).

Everything is synthetic: records follow the V3 results.jsonl schema, the test
list follows the D1 schemas. No torch, so this runs with the Thor host's pytest.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from eval.overlay import draw_overlay
from eval.score import center_in_box, iou, load_results, score_item, summarize

REPO = Path(__file__).resolve().parents[1]

PRESENT = {"item_id": "img_t_q01", "image": "img_t.jpg", "instruction": "Go to the box on the floor.",
           "category": "direct", "target_object_id": "img_t_box"}
ABSENT = {"item_id": "img_t_q02", "image": "img_t.jpg", "instruction": "Go to the blue ball.",
          "category": "absent", "target_object_id": None}
GT = [100, 100, 200, 200]
OBJECTS = {"schema": "objects/v1", "image_size": [640, 480],
           "images": {"img_t.jpg": [{"object_id": "img_t_box", "label": "cardboard box on the floor",
                                     "bbox_px": GT}]}}


def make_rec(item, seed=0, *, found=True, bbox_px=(120, 120, 180, 180), parse_error=None,
             finish_reason="stop", model="qwen3.5-9b", mode="nothink", latency_s=1.5,
             n_output_tokens=24):
    """One results.jsonl line in the full V3 schema.

    parsed.bbox is in the model's 0-1000 coordinates and bbox_px in image pixels,
    as the runner writes them, so a scorer that reads the wrong one gets caught.
    """
    if parse_error is not None:
        answer, parsed, bbox_px = "The box is probably somewhere on the left.", None, None
    elif found:
        box = list(bbox_px) if bbox_px is not None else None
        norm = None if box is None else [box[0] * 1000 / 640, box[1] * 1000 / 480,
                                         box[2] * 1000 / 640, box[3] * 1000 / 480]
        answer = json.dumps({"found": True, "bbox_2d": norm})
        parsed = {"found": True, "bbox": norm, "label": None, "n_boxes": 1 if box else 0}
        bbox_px = box
    else:
        answer = '{"found": false}'
        parsed = {"found": False, "bbox": None, "label": None, "n_boxes": 0}
        bbox_px = None
    return {
        "run_id": f"{model}_{mode}/20261120_100000", "item_id": item["item_id"], "image": item["image"],
        "instruction": item["instruction"], "category": item["category"], "model": model, "mode": mode,
        "seed": seed, "prompt_version": "grounding_v1", "raw_text": answer, "thinking_text": "",
        "answer_text": answer, "parsed": parsed, "parse_error": parse_error, "bbox_px": bbox_px,
        "finish_reason": finish_reason, "n_input_tokens": 912, "n_output_tokens": n_output_tokens,
        "latency_s": latency_s, "model_image_wh": [640, 480], "image_wh": [640, 480],
        "timestamp": "2026-11-20T10:00:00",
    }


# ---------------------------------------------------------------- geometry

def test_center_in_box_inside_edge_outside():
    gt = [10, 10, 20, 20]
    assert center_in_box([12, 12, 18, 18], gt)        # centre (15, 15)
    assert center_in_box([0, 10, 20, 20], gt)         # centre (10, 15): on the left edge
    assert center_in_box([20, 20, 20, 20], gt)        # centre (20, 20): the corner
    assert not center_in_box([0, 0, 10, 10], gt)      # centre (5, 5)
    assert not center_in_box([21, 10, 21, 20], gt)    # centre (21, 15): just right of the box


def test_iou_identical_disjoint_half():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert iou([0, 0, 10, 10], [10, 0, 20, 10]) == 0.0              # touching edges share no area
    assert iou([0, 0, 10, 10], [0, 0, 10, 5]) == pytest.approx(0.5)  # 50 / 100
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)  # 50 / 150


# ---------------------------------------------------------------- one answer

def test_score_hit():
    s = score_item(make_rec(PRESENT, bbox_px=[120, 120, 180, 180]), GT)
    assert s == {"outcome": "hit", "correct": True, "iou": pytest.approx(3600 / 10000)}


def test_score_miss_center_outside():
    # overlaps the correct box (IoU > 0) but its centre (175, 225) is below it
    s = score_item(make_rec(PRESENT, bbox_px=[150, 150, 200, 300]), GT)
    assert s == {"outcome": "miss", "correct": False, "iou": pytest.approx(2500 / 15000)}


def test_score_found_without_box_is_miss():
    s = score_item(make_rec(PRESENT, bbox_px=None), GT)
    assert s == {"outcome": "miss", "correct": False, "iou": None}


@pytest.mark.parametrize("box,gt", [
    ([150, 120, 150, 180], GT),                    # zero width, centre (150, 150) inside the correct box
    ([120, 150, 180, 150], GT),                    # zero height
    ([640, 306, 640, 384], [508, 309, 640, 379]),  # clamped to the right image edge the correct box touches
])
def test_score_zero_area_box_is_miss(box, gt):
    # a box clamped down to a line is not a detection of the object
    s = score_item(make_rec(PRESENT, bbox_px=box), gt)
    assert s == {"outcome": "miss", "correct": False, "iou": 0.0}


def test_score_missed_detection():
    s = score_item(make_rec(PRESENT, found=False), GT)
    assert s == {"outcome": "missed_detection", "correct": False, "iou": None}


def test_score_true_reject():
    s = score_item(make_rec(ABSENT, found=False), None)
    assert s == {"outcome": "true_reject", "correct": True, "iou": None}


def test_score_false_alarm():
    s = score_item(make_rec(ABSENT, bbox_px=[120, 120, 180, 180]), None)
    assert s == {"outcome": "false_alarm", "correct": False, "iou": None}


@pytest.mark.parametrize("item,gt", [(PRESENT, GT), (ABSENT, None)])
def test_score_parse_fail(item, gt):
    s = score_item(make_rec(item, parse_error="no JSON object found"), gt)
    assert s == {"outcome": "parse_fail", "correct": False, "iou": None}


def test_score_truncated():
    rec = make_rec(PRESENT, parse_error="no JSON object found", finish_reason="length")
    assert score_item(rec, GT) == {"outcome": "truncated", "correct": False, "iou": None}


def test_score_cut_off_answer_is_truncated_even_if_it_parsed():
    # plan: "cut-off answers count as incorrect", even when a box could be read
    rec = make_rec(PRESENT, bbox_px=[120, 120, 180, 180], finish_reason="length")
    assert score_item(rec, GT) == {"outcome": "truncated", "correct": False, "iou": None}


# ---------------------------------------------------------------- summary

def row(item_id, outcome, *, category="direct", seed=0, model="m", mode="nothink", iou=None,
        latency_s=1.0, n_output_tokens=10):
    """One scored answer as summarize() consumes it."""
    return {"item_id": item_id, "category": category, "seed": seed, "model": model, "mode": mode,
            "outcome": outcome, "correct": outcome in ("hit", "true_reject"), "iou": iou,
            "latency_s": latency_s, "n_output_tokens": n_output_tokens}


def test_summarize_rates_overall_and_by_category():
    rows = [
        row("d1", "hit", iou=0.8, latency_s=1.0, n_output_tokens=10),
        row("d2", "miss", iou=0.1, latency_s=2.0, n_output_tokens=20),
        row("s1", "parse_fail", category="spatial", latency_s=3.0, n_output_tokens=30),
        row("a1", "true_reject", category="absent", latency_s=4.0, n_output_tokens=40),
        row("a2", "truncated", category="absent", latency_s=10.0, n_output_tokens=2048),
        row("d1", "hit", mode="think", iou=0.6),
    ]
    out = summarize(rows)
    assert set(out) == {"m_nothink", "m_think"}
    g = out["m_nothink"]
    assert (g["model"], g["mode"]) == ("m", "nothink")
    o = g["overall"]
    assert o["n"] == 5
    assert o["accuracy"] == pytest.approx(2 / 5)
    assert o["hit_rate"] == pytest.approx(1 / 3)          # 3 answers had a target present
    assert o["rejection_rate"] == pytest.approx(1 / 2)
    assert o["mean_iou_hits"] == pytest.approx(0.8)       # the miss's IoU is left out
    assert (o["parse_fail"], o["truncated"]) == (1, 1)
    assert o["latency_s_median"] == pytest.approx(3.0)
    assert o["latency_s_p90"] == pytest.approx(7.6)       # 4 + 0.6 * (10 - 4)
    assert o["output_tokens_median"] == pytest.approx(30)
    assert o["consistency"] is None                       # only one seed
    cats = g["by_category"]
    assert set(cats) == {"direct", "spatial", "absent"}
    assert cats["direct"]["accuracy"] == pytest.approx(0.5)
    assert cats["direct"]["rejection_rate"] is None
    assert cats["absent"]["hit_rate"] is None
    assert cats["absent"]["rejection_rate"] == pytest.approx(0.5)
    assert cats["spatial"]["hit_rate"] == 0.0
    assert cats["spatial"]["mean_iou_hits"] is None
    assert out["m_think"]["overall"]["accuracy"] == 1.0


def test_summarize_consistency():
    rows = [row("A", "hit", seed=s, iou=0.7) for s in (0, 1, 2)]
    rows += [row("B", "hit", seed=0, iou=0.7), row("B", "hit", seed=1, iou=0.7), row("B", "miss", seed=2)]
    assert summarize(rows)["m_nothink"]["overall"]["consistency"] == pytest.approx(0.5)


def test_summarize_consistency_counts_always_wrong_as_consistent():
    rows = [row("A", "hit", seed=s, iou=0.7) for s in (0, 1, 2)]
    rows += [row("B", "miss", seed=s) for s in (0, 1, 2)]
    assert summarize(rows)["m_nothink"]["overall"]["consistency"] == pytest.approx(1.0)


# ---------------------------------------------------------------- loading

def test_load_results_skips_broken_last_line(tmp_path):
    p = tmp_path / "results.jsonl"
    good = [make_rec(PRESENT), make_rec(ABSENT, found=False)]
    p.write_text("".join(json.dumps(r) + "\n" for r in good) + '{"item_id": "x', encoding="utf-8")
    records, n_broken = load_results(p)
    assert [r["item_id"] for r in records] == ["img_t_q01", "img_t_q02"]
    assert n_broken == 1


def test_load_results_skips_broken_line_left_by_a_resumed_run(tmp_path):
    # interrupted mid-write, then --resume appended after the half-written line
    p = tmp_path / "results.jsonl"
    p.write_text(json.dumps(make_rec(PRESENT)) + '\n{"item_id": "x\n' + json.dumps(make_rec(ABSENT)) + "\n",
                 encoding="utf-8")
    records, n_broken = load_results(p)
    assert [r["item_id"] for r in records] == ["img_t_q01", "img_t_q02"]
    assert n_broken == 1


# ---------------------------------------------------------------- CLI

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


PROMPT_SHA = hashlib.sha256(b"grounding prompt v1").hexdigest()


def write_run(run_dir, records, manifest_sha=None, seeds=(0,)):
    """Write results.jsonl; with manifest_sha also config.json with the runner's keys (V3)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    if manifest_sha is not None:
        config = {"run_id": f"qwen3.5-9b_nothink_{run_dir.name}", "model_key": "qwen3.5-9b", "mode": "nothink",
                  "seeds": list(seeds), "coord_mode": "norm1000", "prompt_path": "prompts/grounding_v1.txt",
                  "prompt_version": "grounding_v1", "prompt_sha256": PROMPT_SHA,
                  "manifest_path": "data/manifest.jsonl", "manifest_sha256": manifest_sha, "n_items": 2,
                  "limit": None, "image_tag": "vla_lab:hf-5.23.0"}
        (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


@pytest.fixture
def frozen(tmp_path):
    """A frozen two-item test list, its image, and one complete nothink run."""
    data = tmp_path / "data"
    (data / "images").mkdir(parents=True)
    Image.new("RGB", (640, 480), (128, 128, 128)).save(data / "images" / "img_t.jpg")
    objects, manifest = data / "objects.json", data / "manifest.jsonl"
    objects.write_text(json.dumps(OBJECTS, indent=2), encoding="utf-8")
    manifest.write_text(json.dumps(PRESENT) + "\n" + json.dumps(ABSENT) + "\n", encoding="utf-8")
    (data / "FROZEN.md").write_text(
        "# Frozen test list\n\nDate: 2026-11-20\n\n"
        f"- objects.json sha256: {sha256(objects)}\n- manifest.jsonl sha256: {sha256(manifest)}\n\n"
        "| Category | Items |\n|---|---|\n| direct | 1 |\n| absent | 1 |\n", encoding="utf-8")
    run = tmp_path / "runs" / "qwen3.5-9b_nothink" / "20261120_100000"
    write_run(run, [make_rec(PRESENT, bbox_px=[120, 120, 180, 180]), make_rec(ABSENT, found=False)],
              manifest_sha=sha256(manifest))
    return SimpleNamespace(data=data, objects=objects, manifest=manifest, run=run, out=tmp_path / "out")


def run_cli(f, *run_dirs):
    args = [*(run_dirs or (f.run,)), "--objects", f.objects, "--manifest", f.manifest, "--out", f.out]
    return subprocess.run([sys.executable, "-m", "eval.score", *map(str, args)], cwd=REPO,
                          capture_output=True, text=True)


def test_cli_writes_metrics_summary_and_overlays(frozen):
    r = run_cli(frozen)
    assert r.returncode == 0, r.stderr
    metrics = json.loads((frozen.out / "metrics.json").read_text(encoding="utf-8"))
    o = metrics["groups"]["qwen3.5-9b_nothink"]["overall"]
    assert (o["n"], o["accuracy"], o["hit_rate"], o["rejection_rate"]) == (2, 1.0, 1.0, 1.0)
    assert "qwen3.5-9b" in (frozen.out / "summary.md").read_text(encoding="utf-8")
    pngs = sorted(p.name for p in (frozen.out / "overlays").iterdir())
    assert pngs == ["img_t_q01_qwen3.5-9b_nothink_s0.png", "img_t_q02_qwen3.5-9b_nothink_s0.png"]


def test_cli_scores_resumed_run_and_reports_broken_line(frozen):
    good = [make_rec(PRESENT), make_rec(ABSENT, found=False)]
    (frozen.run / "results.jsonl").write_text(
        json.dumps(good[0]) + '\n{"item_id": "img_t_q0\n' + json.dumps(good[1]) + "\n", encoding="utf-8")
    r = run_cli(frozen)
    assert r.returncode == 0, r.stderr
    metrics = json.loads((frozen.out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["groups"]["qwen3.5-9b_nothink"]["overall"]["n"] == 2
    assert metrics["runs"][0]["broken_lines_skipped"] == 1


@pytest.mark.parametrize("change,name", [
    ("delete_frozen", "FROZEN.md"),
    ("edit_objects", "objects.json"),
    ("edit_manifest", "manifest.jsonl"),
])
def test_cli_refuses_unfrozen(frozen, change, name):
    if change == "delete_frozen":
        (frozen.data / "FROZEN.md").unlink()
    elif change == "edit_objects":
        frozen.objects.write_text(frozen.objects.read_text(encoding="utf-8").replace("100", "101"),
                                  encoding="utf-8")
    else:
        with frozen.manifest.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({**ABSENT, "item_id": "img_t_q03", "instruction": "Go to the cat."}) + "\n")
    r = run_cli(frozen)
    assert r.returncode != 0
    assert name in r.stderr
    assert not (frozen.out / "metrics.json").exists()


@pytest.mark.parametrize("rec", [
    make_rec({**PRESENT, "item_id": "img_t_q99"}),                           # not in the manifest
    make_rec({**PRESENT, "instruction": "Go to the black bag on the floor."}),  # other test-list version
])
def test_cli_refuses_records_not_in_manifest(frozen, rec):
    write_run(frozen.run, [rec])
    r = run_cli(frozen)
    assert r.returncode != 0
    assert rec["item_id"] in r.stderr
    assert not (frozen.out / "metrics.json").exists()


def test_cli_refuses_two_runs_of_same_model_and_mode(frozen):
    second = frozen.run.parent / "20261121_090000"
    write_run(second, [make_rec(PRESENT), make_rec(ABSENT, found=False)], manifest_sha=sha256(frozen.manifest))
    r = run_cli(frozen, frozen.run, second)
    assert r.returncode != 0
    assert "nothink" in r.stderr
    assert not (frozen.out / "metrics.json").exists()


def test_cli_refuses_duplicate_item_seed_pairs(frozen):
    # E1 review 7(b): a doubled answer would be counted twice
    write_run(frozen.run, [make_rec(PRESENT), make_rec(PRESENT), make_rec(ABSENT, found=False)])
    r = run_cli(frozen)
    assert r.returncode != 0
    assert "duplicate" in r.stderr and "img_t_q01" in r.stderr
    assert not (frozen.out / "metrics.json").exists()


@pytest.mark.parametrize("problem", ["other_manifest", "no_config"])
def test_cli_refuses_run_not_made_on_frozen_manifest(frozen, problem):
    # E1 review answer 5: the run's config.json must name the frozen manifest's sha256
    cfg = frozen.run / "config.json"
    if problem == "no_config":
        cfg.unlink()
    else:
        config = json.loads(cfg.read_text(encoding="utf-8"))
        config["manifest_sha256"] = "0" * 64
        cfg.write_text(json.dumps(config), encoding="utf-8")
    r = run_cli(frozen)
    assert r.returncode != 0
    assert "config.json" in r.stderr
    assert not (frozen.out / "metrics.json").exists()


def test_cli_reports_expected_vs_actual_answers(frozen):
    # E1 review 7(c): 2 items x 3 seeds expected, 4 answers recorded
    recs = [make_rec(PRESENT, seed=s) for s in (0, 1, 2)] + [make_rec(ABSENT, found=False, seed=0)]
    write_run(frozen.run, recs, manifest_sha=sha256(frozen.manifest), seeds=(0, 1, 2))
    r = run_cli(frozen)
    assert r.returncode == 0, r.stderr
    run = json.loads((frozen.out / "metrics.json").read_text(encoding="utf-8"))["runs"][0]
    assert (run["n_records"], run["n_expected"]) == (4, 6)
    summary = (frozen.out / "summary.md").read_text(encoding="utf-8")
    assert "4 of 6" in summary and "2 missing" in summary


def test_cli_runs_table_shows_prompt_sha256(frozen):
    r = run_cli(frozen)
    assert r.returncode == 0, r.stderr
    run = json.loads((frozen.out / "metrics.json").read_text(encoding="utf-8"))["runs"][0]
    assert run["prompt_sha256"] == PROMPT_SHA
    assert PROMPT_SHA[:12] in (frozen.out / "summary.md").read_text(encoding="utf-8")


def test_cli_clears_old_overlays(frozen):
    # E1 review 7(a): overlays from an earlier scoring must not linger in a reused --out
    stale = frozen.out / "overlays" / "img_t_q09_qwen3.5-9b_think_s0.png"
    stale.parent.mkdir(parents=True)
    Image.new("RGB", (4, 4)).save(stale)
    r = run_cli(frozen)
    assert r.returncode == 0, r.stderr
    assert sorted(p.name for p in stale.parent.iterdir()) == [
        "img_t_q01_qwen3.5-9b_nothink_s0.png", "img_t_q02_qwen3.5-9b_nothink_s0.png"]


# ---------------------------------------------------------------- overlay

def test_overlay_draws_gt_green_pred_red(tmp_path):
    src = tmp_path / "img.png"
    Image.new("RGB", (640, 480), (128, 128, 128)).save(src)
    out = tmp_path / "sub" / "o.png"
    draw_overlay(src, out, [100, 100, 200, 200], [300, 300, 400, 400], ["img_t_q01: miss", "Go to the box."])
    im = Image.open(out).convert("RGB")
    assert im.width == 640 and im.height > 480              # caption strip under the image
    assert im.getpixel((100, 150)) == (0, 255, 0)           # left edge of the correct box
    assert im.getpixel((300, 350)) == (255, 0, 0)           # left edge of the predicted box
    assert im.getpixel((50, 50)) == (128, 128, 128)         # rest of the image untouched


def test_overlay_without_boxes(tmp_path):
    src = tmp_path / "img.png"
    Image.new("RGB", (640, 480), (128, 128, 128)).save(src)
    draw_overlay(src, tmp_path / "o.png", None, None, ["img_t_q01: parse_fail"])
    assert Image.open(tmp_path / "o.png").getpixel((100, 150)) == (128, 128, 128)
