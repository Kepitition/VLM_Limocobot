# VLM ↔ robot contract, action version 2026-12-09

Same model, inputs and stop-and-go loop as `../robot_test_search_2026-12-02/CONTRACT.md` (Qwen3.5-9B, thinking off; RGB 640×480, depth 640×400, K, T_base_cam, optional T_odom_base). New: the robot also sends its **phase**, and the answer says which **motion** to do at the object.

## Prompt and settings (`deploy.json`)
- `prompts/master_action_phase_v1.txt` (master prompt M2). `{instruction}`, `{phase}` and `{actions}` are filled in at run time. `{actions}` comes from `configs/actions.json`, not from the prompt file.
- `configs/actions.json`: the robot's motions and the words that map to them (`circle`, `star`, `snake`). To add a motion, add it here. The robot must be able to do it.
- `answer_format: "master"`, `method: "auto"`:
  - approach uses B: a floor point, with a floor-plane fallback.
  - arrived uses A: a point on the object.
- `reach_m: 0.3`, `default_center_ahead_m: 0.8`.
- The server builds the model with `LiveVLM.from_deploy(<deploy folder>)` and calls `infer(..., phase=...)`.
  - Older deploy folders have no `from_deploy` and no `phase` argument. Build them as before, and don't pass `phase` to them.

## Input: `phase`
- `"approach"`: on the way to the object. This is the default and the phase at the start of every new instruction.
- `"arrived"`: send this after the robot got `"reached"`. Also send it after it reached a `go_to` goal that was the last one (see the loop below).

## Output fields (all in `base_link`: x forward, y left, metres; yaw in radians)
| field | meaning |
|---|---|
| `action` | what to do now, see below |
| `phase` | the phase this answer is for |
| `motion` | `circle` / `star` / `snake` / `none` / `unsupported`, the motion the instruction asks for |
| `motion_raw` | the model's own word for it, before the mapping |
| `found`, `label` | the object is in view, and its short name |
| `x`, `y`, `yaw` | approach only: the stop goal (0.5 m before the floor point, facing it); else null |
| `goal_odom` | the same goal in odom, if T_odom_base was sent |
| `center`, `center_odom` | arrived + do_motion only: [x, y] of the motion's centre (the object) |
| `center_source` | `"object"` (depth at the object point) or `"default"` (0.8 m straight ahead: object not found or no depth) |
| `distance_m` | distance from the robot to the model's point |
| `point_px` | the model's point in the colour image (for the panel); `bbox_px` is always null |
| `depth_source`, `no_depth`, `method`, `parse_error`, `latency_s`, `raw_text` | for logs |

## `action` values
| phase | action | robot does |
|---|---|---|
| approach | `go_to` | Nav2 to x, y, yaw, then send a new approach frame |
| approach | `reached` | the goal is within 0.3 m: don't drive; send the next frame with phase `arrived` |
| approach | `search` | object not in view: turn 30°, send a new approach frame |
| approach | `none` | unreadable / no position: don't move, ask again |
| arrived | `do_motion` | do `motion` around `center`, then the task is done |
| arrived | `done` | the instruction asks for no motion: the task is done |
| arrived | `unsupported` | the instruction asks for a motion the robot can't do: show it, stop, the task ends |
| arrived | `none` | unreadable: ask again |

In the approach phase, `motion` is for display only. Do the motion from the **arrived** answer: on recorded frames it was right on 88 of 99 arrived frames, against fewer in approach.

## Limits (558 recorded items, 62 frames, red box)
- Found the box on 331 of 342 frames where it was visible. Said "found" on 0 of 216 frames where it was not.
- Arrived frames: found 99/99, with the point on the box and with depth.
- "Spin twice" (not a robot motion) is never answered `unsupported`. It came back as none 41, circle 13 and star 8 of 62. In the deploy check it came back as `star`, so the robot would do a star.
- Tested only with the red box on these recordings. Start with Auto off and the object in view.
