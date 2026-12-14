# Frozen VLM version for the robot test, 2026-12-01

This folder is a copy of the code, prompt and settings chosen for the first robot test (repo commit `ad739ae`, git tag `robot-test-2026-12-01`). Run from **this folder**, so `import vlm` takes the frozen copy, not the repo's `vlm/`. Later changes in the repo don't affect it.

- `vlm/`: runner pieces (engine, parser, coordinates, geometry, locate) and `live.py`, the one-frame API
- `prompts/go_to_object_v1.txt`, `configs/models.json` (Qwen3.5-9B, thinking off)
- `CONTRACT.md`: inputs and outputs for the robot side
- `SHA256SUMS`: check with `sha256sum -c SHA256SUMS` (on the Thor, in this folder)

## Use (Thor, in the Docker image)

```
cd ~/vla_lab
bash docker/run.sh bash -c "cd deploy/robot_test_2026-12-01 && python -m vlm.live \
    --rgb FRAME.jpg --depth FRAME.png --camera camera.json --instruction 'Go to the chair.'"
```
- `camera.json` holds `{"K": [9 numbers], "T_base_cam": 4x4, "T_odom_base": 4x4 (optional)}`.
- Paths are relative to this folder.

The same thing from Python, for a node that keeps the model loaded:
```python
from vlm.live import LiveVLM
vlm = LiveVLM(prompt_path="prompts/go_to_object_v1.txt", models_path="configs/models.json")
goal = vlm.infer(rgb, depth, K, T_base_cam, "Go to the chair.")   # see CONTRACT.md for the fields
```

Checked on 2026-12-01 with recorded keyframes: bag, red box, recycling bin and fire extinguisher all found, with goals at 0.7–2.2 m. A chair behind glass gave `no_depth`, so no goal. The bag at 0.5 m gave goal (0, 0): already there. 2.6–6.5 s per frame. Results: `runs/live_smoke_20261201.json` (laptop, gitignored).
