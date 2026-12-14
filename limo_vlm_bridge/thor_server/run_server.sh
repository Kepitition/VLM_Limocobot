#!/usr/bin/env bash
# Start the Thor server (robot API + operator panel) on 127.0.0.1:8765, holding the vla_lab GPU lock.
# Same image, mounts and lock as ~/vla_lab/docker/run.sh; ~/vla_lab is mounted read-only. Ctrl+C stops it.
#
# Which VLM: VLM_DEPLOY=<folder in ~/vla_lab/deploy> (default robot_test_2026-12-01, the old version).
#   new version with search:  VLM_DEPLOY=robot_test_search_2026-12-02 bash run_server.sh
#   action version (phase + motions): VLM_DEPLOY=robot_test_action_2026-12-09 bash run_server.sh
#
# From the laptop, server + panel forward in one command:
#   ssh -t -L 8765:localhost:8765 thor "bash ~/limo_vlm_bridge/thor_server/run_server.sh"
#   ssh -t -L 8765:localhost:8765 thor "VLM_DEPLOY=robot_test_search_2026-12-02 bash ~/limo_vlm_bridge/thor_server/run_server.sh"
# then open http://localhost:8765
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"          # ~/limo_vlm_bridge/thor_server
vla="$HOME/vla_lab"
deploy="$vla/deploy/${VLM_DEPLOY:-robot_test_2026-12-01}"
image="${VLA_IMAGE:-vla_lab:hf-5.23.0}"
runs="$(dirname "$here")/thor_runs"

if [ ! -d "$deploy" ]; then
  echo "no VLM folder $deploy (VLM_DEPLOY=${VLM_DEPLOY:-})" >&2
  exit 4
fi
echo "VLM folder: $deploy"
exec 9>>"$vla/.gpu.lock"
if ! flock -n 9; then
  echo "GPU busy: another job holds ~/vla_lab/.gpu.lock (see: docker ps)" >&2
  exit 2
fi
if ss -tln | grep -q "127.0.0.1:8765 "; then
  echo "port 8765 is already in use on the Thor (is the server already running?)" >&2
  exit 3
fi
mkdir -p "$runs"
tty_args=()
if [ -t 0 ]; then tty_args=(-it); fi

exec docker run --rm "${tty_args[@]}" --name limo_vlm_server \
  --runtime nvidia --ipc=host --init \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e HF_HOME=/hf_cache -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 \
  -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
  -v "$deploy:/deploy:ro" -v "$vla/hf_cache:/hf_cache" -v "$here:/server:ro" -v "$runs:/runs" \
  -p 127.0.0.1:8765:8765 \
  "$image" python /server/server.py --deploy /deploy --deploy-name "$(basename "$deploy")" --runs /runs --port 8765
