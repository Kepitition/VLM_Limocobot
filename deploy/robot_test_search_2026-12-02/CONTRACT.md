# VLM ↔ robot contract, search version 2026-12-02

Same as `../robot_test_2026-12-01/CONTRACT.md` (same model, same inputs, stop and go), with three differences:

1. **Prompt `prompts/point_floor_v1.txt` (prompt B), method B.**
   - The model gives a point **on the floor in front of the object**; it gives no box.
   - Our code takes the depth at that point, or the per-frame floor plane where depth is missing. The goal is 0.5 m before that point, facing it.
   - Why B: on the recorded bags (93 keyframes, "Go to the bag."), B never said "found" when the bag wasn't in view (0 of 44), and found it in 45 of 49 frames where it was. Positions matched the object-point prompt within 3 cm. Every prompt that asks for a box said "found" on all 16 search frames without the bag.
   - The prompt still has an avoid paragraph. The model may list objects under `avoid`; this version ignores them.
2. **New field `action`**:
   - `"go_to"`: found, with a position → drive to x, y, yaw (`base_link`), as before
   - `"search"`: the model says the object is not in view → the robot turns 30° and sends a new frame
   - `"none"`: unreadable answer, or found but no position (no depth and no floor hit) → don't move
3. `bbox_px` is always `null`; draw only `point_px`.

All other output fields as before, plus `method` ("B") and `depth_source` ("depth" or "floor_plane").

Selected by `deploy.json`: `{"prompt": "prompts/point_floor_v1.txt", "models": "configs/models.json", "method": "B"}`. The server builds `LiveVLM(prompt_path=…, models_path=…, method=…)` from it.

Limits: B missed the bag in 4 of 49 frames where it was visible. Then the robot turns past it and should see it again on a later turn. It has been tested only on the bag recordings. With other objects, start a few runs with the object in view and with Auto off.
