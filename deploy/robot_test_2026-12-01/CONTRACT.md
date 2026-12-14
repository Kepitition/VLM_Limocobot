# VLM ↔ robot contract, robot test 2026-12-01

Scope of this first test: **go to a named object that is in view**. There is no search and no avoidance, and the robot works **stop and go**:
1. The robot stands still and sends one frame.
2. The VLM side returns a goal relative to the robot.
3. Nav2 drives there; the robot stops.
4. Repeat if needed.

## Model and version
- Qwen3.5-9B (`Qwen/Qwen3.5-9B`), official weights, bf16, thinking off, seed 0; sampling from the model card (`configs/models.json`, `qwen3.5-9b` → `nothink`); `max_new_tokens` 2048.
- Prompt `prompts/go_to_object_v1.txt`. It is generic: the object comes only from the instruction ("Go to the chair.", "Go to the bag.").
- Runs on the Jetson Thor in the Docker image `vla_lab:hf-5.23.0` (NGC PyTorch 26.05 + transformers 5.23.0).
- About 3–7 s per frame; the first load takes about 20 s.
- The code is a frozen copy in this folder; `SHA256SUMS` lists every file.

## Inputs (robot → VLM side), one frame

| input | format | source on the Limo |
|---|---|---|
| RGB image | 640×480, rgb8. **Not cropped:** the VLM uses all 480 rows | `/camera/color/image_raw` |
| Depth image | 640×400, `16UC1` in millimetres (or `32FC1` in metres, converted automatically). Depth pixel (u, v) = colour pixel (u, v) for rows 0–399; colour rows 400–479 have no depth | `/camera/depth/image_raw`, the frame nearest in time to the colour frame |
| Camera calibration | K, 9 numbers (fx, 0, cx, 0, fy, cy, 0, 0, 1). Recorded values: fx = fy = 489.27, cx = 325.64, cy = 213.73 | `/camera/color/camera_info` → `k` |
| Camera position | 4×4 pose of `camera_color_optical_frame` in `base_link` (`T_base_cam`). Recorded: translation ≈ (0.180, 0.030, 0.180) m, optical z along base x | TF `base_link → camera_color_optical_frame` |
| Instruction | text, e.g. "Go to the chair." | operator |
| Robot pose (optional) | 4×4 pose of `base_link` in `odom` at the image time | TF `odom → base_link` |

## Output (VLM side → robot), one JSON per frame

```json
{"found": true, "frame": "base_link", "x": 0.81, "y": -0.15, "yaw": -0.18,
 "distance_m": 1.32, "no_depth": false, "label": "bag",
 "goal_odom": null, "point_px": [438.0, 244.0], "bbox_px": [351.0, 183.0, 529.0, 308.0],
 "object_base": [1.30, -0.22, 0.11], "latency_s": 6.5}
```
- **`x`, `y`, `yaw`**: the goal **relative to the robot when the frame was taken**, in `base_link`: x forward, y to the left, metres; yaw in radians, + to the left. It is 0.5 m before the object, on the robot → object line, facing the object.
  - If the object is nearer than 0.5 m, the goal is (0, 0, yaw): the robot is already there.
- **Send a goal only if** `found` is true and `no_depth` is false and `x` is not null. Otherwise don't move: the object wasn't found, or there's no depth at the model's point (glass, black or shiny surfaces, or the object in the bottom 80 rows).
- `goal_odom` = [x, y, yaw] in `odom`, filled only if the robot pose was sent.
- `distance_m` is the distance to the object. `point_px` / `bbox_px` are where the model saw it, in image pixels (for logging and overlays).

## On the robot: from the output to Nav2
- A `NavigateToPose` goal, or `/goal_pose`, as a `geometry_msgs/PoseStamped`:
  - `header.frame_id = "base_link"`, `position = (x, y, 0)`
  - `orientation = (0, 0, sin(yaw/2), cos(yaw/2))`
- Nav2 converts it into its global frame when it receives it. With stop and go the robot hasn't moved since the image, so the goal is exact.
- Nav2 without a map: global frame `odom`, rolling-window costmaps, no static layer, no AMCL, obstacles from the LiDAR. It needs a correct `odom → base_link` from the driver; a heading error there makes the robot circle.

## Known limits (from the recorded bags)
- The model can mark a similar object when the target isn't in view. On the recordings, prompt A did this on every search frame without the bag (16/16). **Start each test with the object in view.**
- Depth is missing on about 25–60 % of pixels, especially on glass, the shiny floor and black objects. The goal is then `no_depth`; the robot should not move.
- Low objects (e.g. the red box, about 10 cm high) may not be in the LiDAR costmap.
