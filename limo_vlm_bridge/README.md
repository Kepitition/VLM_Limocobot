# limo_vlm_bridge: robot side of the VLM "go to an object" test

The robot captures a camera frame when the Thor server asks for one, and drives to the VLM's goal with Nav2 **only after the operator presses Drive**. Interface: `ROBOT_API.md`.

On the robot it lives in `~/limo_vlm_bridge/`. Nothing in `~/limo_ros2_ws` or `~/vla_lab` is changed.

## Logging in (every terminal)
Open an SSH session on the robot. The Thor is called `thor` below (an entry in the laptop's `~/.ssh/config`).
At `ros:noetic(1) foxy(2) ?` type **2**.

## Start, one terminal each
| terminal | command | ready when you see |
|---|---|---|
| 1 driver | `ros2 launch limo_bringup limo_start.launch.py` | `Now lidar is scanning...` |
| 2 camera | `ros2 launch astra_camera dabai_dc1.launch.xml uvc_product_id:=0x0557 depth_registration:=true` | the camera node keeps running without errors |
| 3 Nav2 | `ros2 launch nav2_bringup navigation_launch.py params_file:=$HOME/limo_vlm_bridge/config/nav2_odom_vlm_rpp.yaml use_sim_time:=false` (auto spin; the older DWB settings: `nav2_odom_vlm.yaml`) | `Managed nodes are active` |
| 4 link | real test: `THOR_SSH=user@thor-address bash ~/limo_vlm_bridge/start_tunnel.sh` · test without the VLM: `cd ~/limo_vlm_bridge && python3 fake_server.py` | tunnel: no output, keeps running · fake server: its prompt line |
| 5 bridge | `cd ~/limo_vlm_bridge && python3 vlm_bridge.py` (add `--dry-run` to never move) | `connected to http://127.0.0.1:8765` |

No `map → odom` transform is needed: Nav2 runs in `odom`. Don't touch terminals 1–5 once they run.

## Thor server + panel (terminal 6, on the laptop)
```bash
# old version (no search):
ssh -t -L 8765:localhost:8765 thor "bash ~/limo_vlm_bridge/thor_server/run_server.sh"
# new version with search:
ssh -t -L 8765:localhost:8765 thor "VLM_DEPLOY=robot_test_search_2026-12-02 bash ~/limo_vlm_bridge/thor_server/run_server.sh"
# action version (phase + motions at the object):
ssh -t -L 8765:localhost:8765 thor "VLM_DEPLOY=robot_test_action_2026-12-09 bash ~/limo_vlm_bridge/thor_server/run_server.sh"
```
Action version: the Drive button shows the next step (`Drive (step n/8)`, `Continue: arrived frame`, `Do circle`,
`Ask again`); the panel shows the phase, the action, the motion (and the model's word for it), the centre, and a red
banner for UNSUPPORTED. Every answer is logged in `thor_runs/<date>/answers.jsonl` (phase, action, motion, raw_text,
latency) as well as in each request's folder.
Ready at `VLM ready in .. s: ... -- <version>`. Open http://localhost:8765. The panel shows the version, the action
(`go_to` / `search` / `none`), the search turns (n / 12), and the buttons **Drive** (go_to), **Turn 30° left**
(search) and **Stop**. **Auto** (off by default) presses Drive / Turn by itself; Stop always works and turns Auto off.

## Testing without the VLM (terminal 4 = fake server)
Type into the fake server:
```
capture Go to the water bottle.      # any text; the robot sends a frame, saved in fake_runs/r1/
drive 0.5 0 0                        # a goal 0.5 m straight ahead (x y yaw_deg in base_link) for the last capture
drive-bad no_depth                   # must be refused (also: found, null)
turn                                 # a search turn: 30 deg left, then "turned" (type capture again for a frame)
arrived Go to the box and do a circle.  # a capture with phase "arrived"
motion circle 0.8 0                  # a circle around (0.8, 0) in base_link of the last capture (also star, snake)
stop
```
With `--dry-run` the bridge reports `refused: dry run: would send odom goal (...)` instead of moving.

## Stopping
- Robot moving and something looks wrong: **pick it up first**, then press Stop in the panel (or type `stop` in the fake server), or Ctrl+C in terminal 5 (it cancels the goal on exit).
- To shut down: Ctrl+C in terminals 5, 4, 3, 2, 1.

## Logs
Every frame: `~/limo_vlm_bridge/runs/<date>/<time>_<req_id>/` with `rgb.png`, `depth.png`, `meta.json`, `goals.jsonl` (every Drive press), `events.jsonl`.

## Tests (no ROS, no motion)
```bash
cd ~/limo_vlm_bridge && python3 -m pytest -q tests
```
