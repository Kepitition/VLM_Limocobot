# Frozen VLM search version, 2026-12-02

A copy of the code, prompt and settings for the search test (git tag `robot-test-search-2026-12-02`). The basic version `../robot_test_2026-12-01` is unchanged.
- `deploy.json` names the prompt and the method.
- `CONTRACT.md` lists what differs from the basic version.
- `SHA256SUMS` lists every file; check with `sha256sum -c SHA256SUMS`.

Start the bridge server with this version:
```
VLM_DEPLOY=robot_test_search_2026-12-02 bash ~/limo_vlm_bridge/thor_server/run_server.sh
```

Check one recorded frame directly (Thor, from ~/vla_lab):
```
bash docker/run.sh bash -c "cd deploy/robot_test_search_2026-12-02 && python -m vlm.live --method B \
    --prompt prompts/point_floor_v1.txt --frames /workspace/data/bags_v2/frames.jsonl \
    --data-root /workspace/data/bags_v2 --frame-id d07_kf021 --instruction 'Go to the bag.'"
```
