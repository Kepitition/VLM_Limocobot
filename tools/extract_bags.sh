#!/usr/bin/env bash
# Extract the 1 Hz keyframes of test list v2 from the Robot team's bags.
#
# Usage (on the Thor, from anywhere): bash tools/extract_bags.sh [extra args for tools/extract_bags.py]
#
# CPU only: plain `docker run` in the vla_lab image, no nvidia runtime and no GPU lock.
# The bags are mounted read-only. rosbags and its dependencies (not in the image) are installed
# once into ~/vla_lab/.pylib (gitignored) with pinned versions; the image's own numpy is used.
# Env: VLA_IMAGE (default vla_lab:hf-5.23.0), BAGS_DIR (default ~/SSY226_Group12_rosbags).
set -euo pipefail

image="${VLA_IMAGE:-vla_lab:hf-5.23.0}"
bags="${BAGS_DIR:-$HOME/SSY226_Group12_rosbags}"
repo="$(cd "$(dirname "$0")/.." && pwd)"
pins="rosbags==0.11.10 apsw==3.54.1.0 backports.zstd==1.8.0 lz4==4.4.5 ruamel.yaml==0.19.1 ruamel.yaml.clib==0.2.15"

docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/workspace/.pylib \
  -v "$repo:/workspace" -v "$bags:/bags:ro" -w /workspace "$image" \
  bash -c '
    set -e
    python -c "import importlib.metadata as m; assert m.version(\"rosbags\") == \"0.11.10\"" 2>/dev/null \
      || pip install -q --no-deps --upgrade --target /workspace/.pylib '"$pins"'
    python tools/extract_bags.py --bags /bags/drive_test_video_06 /bags/drive_test_drive_07 \
      --out data/bags_v2 --summary reports/data/D3/extract_summary.json "$@"
  ' _ "$@"
