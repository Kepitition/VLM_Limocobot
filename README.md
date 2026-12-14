# VLM_Limocobot

Language-grounded navigation for the AgileX Limo Cobot. A pretrained vision-language model (Qwen3.5-9B, no fine-tuning) reads an instruction and one camera image and points at the destination. Depth and the camera calibration turn that point into a goal for the robot's navigation stack (Nav2).

```
instruction + RGB image -> VLM -> point in the image -> depth / floor plane -> goal (x, y, yaw) -> Nav2
```

The model runs on an NVIDIA Jetson AGX Thor. The robot stops, sends one frame, gets a goal back, drives there and repeats.

## Folders

| Folder | Contents |
|---|---|
| `vlm/` | Model engine, answer parsing, coordinate conversion, geometry, batch runner (`run_grounding.py`), one-frame API (`live.py`) |
| `prompts/` | All prompt versions that were tested |
| `configs/` | Model settings (`models.json`), robot motions (`actions.json`), smaller test lists |
| `data/` | Test lists and labels, and the 5 still images of the first test |
| `eval/` | Scoring of recorded runs |
| `tools/` | Keyframe extraction from rosbags, annotation page, visualization (`VIZ.md`) |
| `deploy/` | Frozen versions used on the robot, each with its inputs and outputs in `CONTRACT.md` |
| `limo_vlm_bridge/` | Robot side: ROS 2 node that sends frames and drives Nav2 goals, the server on the Thor, and the operator panel |
| `docker/` | Image definition and run script for the Thor |
| `reports/eval/` | Scores of the still-image test, with example images |
| `tests/` | Unit tests |

## Running

Build the image on the Thor and start a run from the repository root:

```bash
docker build -t vla_lab:hf-5.23.0 docker/
bash docker/run.sh --detach python -m vlm.run_grounding \
  --model qwen3.5-9b --mode nothink --seeds 0 1 2 \
  --manifest data/manifest.jsonl --prompt prompts/grounding_v2.txt \
  --images data/images --out runs/still_images
```

The scripts in `deploy/` and `tools/` assume the repository is at `~/vla_lab` on the Thor. Every answer is written as one JSON line to `results.jsonl` in the run folder. Score and view a run with:

```bash
python3 -m eval.score RUN_DIR --objects data/objects.json --manifest data/manifest.jsonl --out reports/eval/my_run
python3 -m tools.viz html RUN_DIR --objects data/objects.json --out view.html
```

Run the unit tests with `python3 -m pytest` (needs `numpy` and `pillow`; two tests also need PyTorch and are skipped without it).

## Data

- `data/`: 39 grounding instructions on 5 still images from the robot's front camera.
- `data/bags_v2/`: labels and instructions for 93 keyframes from two recorded drives to a bag.
- `data/action_v3/`: labels and instructions for 62 keyframes from a drive to a red box, with a motion to do on arrival.

People in the keyframe images of `bags_v2` and `action_v3` are blurred. The reported results were measured on the original, unblurred images, so a new run on these files can differ slightly. The depth images are not included.
