# Frozen VLM action version, 2026-12-09

A copy of the code, prompt (M2, `master_action_phase_v1`), motion list and settings for the action test (git tag `robot-test-action-2026-12-09`). The earlier versions `../robot_test_2026-12-01` and `../robot_test_search_2026-12-02` are unchanged.
- `deploy.json` names the prompt, format, method, motion list and distances.
- `CONTRACT.md` lists the inputs, outputs and robot actions.
- `SHA256SUMS` lists every file; check with `sha256sum -c SHA256SUMS`.

Start the bridge server with this version (once the server supports `from_deploy` and `phase`):
```
VLM_DEPLOY=robot_test_action_2026-12-09 bash ~/limo_vlm_bridge/thor_server/run_server.sh
```

Check one recorded frame directly (Thor, from ~/vla_lab):
```
bash docker/run.sh bash -c "cd deploy/robot_test_action_2026-12-09 && python -m vlm.live --deploy . \
    --frames /workspace/data/action_v3/frames.jsonl --data-root /workspace/data/action_v3 \
    --frame-id a02_kf055 --phase arrived --instruction 'Go to the red box and do a circle around it when reached.'"
```
Deploy check on 9 recorded frames: 3–4 s per answer. Results are in `runs/action_deploy_check/results.json` on the Thor.
