# Robot ↔ Thor server interface, robot test 2026-12-01

The interface between the robot side (`vlm_bridge.py`) and the Thor server with the operator panel (`thor_server/`). Version: `robot-api-1`.

## Connection
- The Thor server listens on **`127.0.0.1:8765`** on the Thor (plain HTTP, JSON).
- The robot reaches it through an SSH port forward that the robot opens itself: `autossh -N -L 8765:localhost:8765 <user>@<thor-address>`. On the robot the server is `http://127.0.0.1:8765`.
- The robot only makes requests; the server never calls the robot. It is the only robot that talks to this server.
- The operator panel is served by the same server (the operator's browser reaches it through e.g. `ssh -L 8765:localhost:8765 thor` from the laptop).

## 1. Poll for work: `GET /robot/poll?wait=20`
Long poll: the server answers as soon as there is a command, or after `wait` seconds with `none`. The robot polls again right after each answer.

Answers (always HTTP 200, JSON):
```json
{"cmd": "none"}
{"cmd": "capture", "req_id": "r7", "instruction": "Go to the bag."}
{"cmd": "drive",   "req_id": "r7", "goal": { ...the LiveVLM.infer() JSON for r7, unchanged... }}
{"cmd": "turn",    "req_id": "r7", "search_id": "r5", "turn": 3, "angle_deg": 30, "goal": {"action": "search", ...}}
{"cmd": "motion",  "req_id": "r9", "search_id": "r5", "goal": {"action": "do_motion", "motion": "circle", "center": [0.76, 0.09], ...}}
{"cmd": "stop"}
```
- Action version (2026-12-09): `capture` also has `"phase": "approach" | "arrived"`, and the robot returns it in `meta.phase`. `drive` also has `search_id` (the instruction's first `req_id`) and `step` (1–8). `motion` is new; see the action version section below.
- `turn` (added 2026-12-02, search version): one search step, 30° to the left. `search_id` is the `req_id` of the instruction that started the search (all frames of one search share it); `turn` is this turn's number, 1–12. The robot turns, waits until it stands still, and reports `turned`. The server then sends a new `capture` with the same instruction. The robot never captures by itself after a turn.
- `instruction`: any free text the operator typed; the robot never interprets it and returns it unchanged in `meta.instruction`.
- `req_id`: a string the server makes, unique per instruction. A `drive` must carry the `req_id` of the frame it belongs to.
- Each command is delivered **once**: after the server has returned it, it is gone from the queue. `stop` takes priority over anything else queued.
- The panel's **Drive** button queues `drive`. Its **Stop** button queues `stop`. The panel needs both.
- The panel should only enable Drive when `found` is true, `no_depth` is false and `x` is not null. The robot checks this again and refuses otherwise.

## 2. Send the frame: `POST /robot/frame` (multipart/form-data)
Sent once after each `capture`. Parts:

| part | content |
|---|---|
| `meta` | JSON, see below |
| `rgb` | PNG, 640×480, 8-bit RGB, not cropped (`/camera/color/image_raw`) |
| `depth` | PNG, 640×400, 16-bit grey, millimetres, 0 = no depth (`/camera/depth/image_raw`, nearest in time) |

`meta`:
```json
{"req_id": "r7", "instruction": "Go to the bag.",
 "K": [489.27, 0, 325.64, 0, 489.27, 213.73, 0, 0, 1],
 "T_base_cam":  [[...4 rows of 4...]],
 "T_odom_base": [[...4 rows of 4...]],
 "stamp_rgb": 1795698488.912, "stamp_depth": 1795698488.897,
 "api": "robot-api-1"}
```
- `T_base_cam`: pose of `camera_color_optical_frame` in `base_link`. `T_odom_base`: pose of `base_link` in `odom` at `stamp_rgb`. Pass both to `LiveVLM.infer(rgb, depth, K, T_base_cam, instruction, T_odom_base=...)`.
- Server answer: `{"ok": true}` (HTTP 200) once the frame is stored. The server runs the VLM and shows the result in the panel; the robot does not wait for it.

## 3. Report status: `POST /robot/status` (JSON)
```json
{"req_id": "r7", "state": "driving", "detail": "goal odom (1.21, 0.33, 0.12)", "t": 1795698500.1}
```
`state` is one of:

| state | meaning |
|---|---|
| `ready` | robot side started and idle (sent at start, `req_id` null) |
| `capturing` | got `capture`, taking the frame |
| `sent` | frame posted |
| `capture_failed` | no camera frame, no depth or no TF; `detail` says which |
| `refused` | got `drive` but did not move: wrong `req_id`, goal not usable, robot moved since the frame, or Nav2 not ready; `detail` says which |
| `driving` | goal sent to Nav2 |
| `arrived` | Nav2 succeeded |
| `failed` | Nav2 aborted or rejected the goal |
| `stopped` | goal or turn cancelled after `stop` |
| `turning` | got `turn`, Nav2 Spin running |
| `turned` | the turn finished (at least 20° measured in odom) and the robot is still; the server asks for the next frame |
| `moving` | got `motion`; also after each waypoint ("circle waypoint 3/12 reached") |
| `motion_done` | the last waypoint of the motion was reached: the task is done |

Server answer: `{"ok": true}`. The panel shows the latest state.

## Robot behaviour (for the panel's wording)
- The robot never moves without a `drive`. It drives only for the `req_id` of the last frame it sent, and only if `found` is true, `no_depth` is false and `x` is not null.
- It converts the goal from `base_link` into `odom` itself (using `T_odom_base` from the frame) and sends a Nav2 `NavigateToPose` goal in `odom`. **Nav2 Foxy (0.4.7) on the Limo does not convert goal frames**, so a `base_link` goal must not be passed to it directly. The `CONTRACT.md` line "Nav2 converts it into its global frame" is not true on this robot.
- It refuses to drive if it has moved more than 5 cm or 3° since the frame was taken.
- A goal of (0, 0, yaw) only turns the robot on the spot.
- After `arrived`, `failed` or `stopped` it waits for the next `capture`.

## Search version (VLM folder robot_test_search_2026-12-02)
- The VLM result has `action`: `go_to` (drive as above), `search` (object not in view: turn and look again), `none` (unreadable answer, or found but no depth at the point: don't move). The old folder sends no action; the server then sends `"action": null` and the robot behaves as before.
- `drive` is refused if `action` is present and not `go_to`.
- `turn` is checked by the robot (`bridge_core.check_turn`): the `req_id` of the last frame, `action == "search"`, Nav2's `spin` action server ready, fewer than 12 turns done in this `search_id`. Then Nav2 Spin with `target_yaw` 0.5236 (Foxy `nav2_msgs/action/Spin`, left = positive).
- After Spin: wait 0.5 s, then until two odom poses 0.2 s apart differ by less than 5 mm and 0.5° (at most 3 s). The turn is measured in odom; less than 20° means Spin stopped early (Foxy Spin ends "successfully" when an obstacle is close), and the robot reports `failed`.
- The 12th turn brings the robot back to where it started: the server takes no frame after it and shows "not found after a full turn".
- Never captures while turning or driving (`capture_failed`, "robot is moving").
- With `--dry-run` a turn is reported as `turned` without moving (so the search loop and the 12-turn limit can be tested standing still).

## Action version (VLM folder robot_test_action_2026-12-09, deploy.json `"answer_format": "master"`)
- The server builds the model with `LiveVLM.from_deploy(<folder>)` and calls `infer(..., phase=...)` (older folders: as before, no phase).
- One instruction = one task, kept by the server: approach (`go_to` → drive, then a new approach frame; `search` → turn, then a new approach frame; `none` → ask again) → `reached` → a frame with phase `arrived` → `do_motion` (→ `motion`) / `done` / `unsupported` (task ends, nothing moves) / `none` (ask again). A new instruction always starts at approach. `motion` from approach answers is display only.
- Limits: 8 approach drives (server and robot: `check_drive(..., steps_done)`), 12 search turns, Auto asks again at most 3 times in a row.
- `motion` (robot, `bridge_core.check_motion` + `plan_motion`): the `req_id` of the last frame, `action == "do_motion"`, a motion the robot has (`circle`, `star`, `snake`), a `center`, the robot has not moved since the frame (5 cm / 3°), Nav2 ready, and the robot no farther than 1.5 m from the centre. The centre (`base_link` at the frame) is put into odom with the frame's `T_odom_base`, then the motion is a list of Nav2 `NavigateToPose` waypoints in odom, sent one after the other; each faces along the leg that reaches it. **Fixed radius 0.6 m** (`--motion-radius`, at least 0.55 m); no path segment comes closer than 0.5 m to the centre.
  - circle: 16 points every 22.5° on the radius, counter-clockwise seen from above (the object stays on the robot's left); the last one is on the circle at the robot's starting angle.
  - star: 10 points every 36°, inner points on the radius, tips 0.5 m farther out (1.1 m). Needs about 2.4 × 2.4 m of free floor.
  - snake: step to 0.6 m left of the line robot → object, then zig-zag 0.6 / 0.9 m beside it, 0.25 m apart, until at least 0.6 m past the object.
- **Centre fix (server, 2026-12-10).** Close up, the object is below the depth image's last row (400 of 480), so the model's arrived answer has no depth at its point and its centre is the default 0.8 m straight ahead. Then the server takes the reached answer's floor point (`object_base`, from the fitted floor plane, which works close up), 0.10 m farther along the robot → point line (the box's middle), moves it through odom into the arrived frame and sends that as `center` with `center_source: "reached_floor_point"`. The model's own centre stays in `center_vlm` / `center_source_vlm`; `vlm.json` keeps the model's answer unchanged.
- **Auto spin (Nav2 settings `config/nav2_odom_vlm_rpp.yaml`).** The same as `nav2_odom_vlm.yaml` except the path follower: Regulated Pure Pursuit with `use_rotate_to_heading`, so Nav2 turns on the spot before a leg that points more than 0.5 rad (~29°) away from the robot's heading, then drives straight; at each waypoint it turns on the spot to its heading. Same top speeds (0.22 m/s, 0.8 rad/s). Search turns still use Nav2 Spin.
- Any Nav2 failure or rejection stops the motion (`failed`, with the waypoint number); Stop cancels it (`stopped`). Each waypoint has a 45 s limit (`--waypoint-timeout`). With `--dry-run` the robot reports `refused: dry run: would do circle ...` with the waypoints.
