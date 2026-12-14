#!/usr/bin/env bash
# Run a command in the vla_lab image on the Thor, holding the GPU lock.
#
# Usage (Thor):
#   bash docker/run.sh <cmd...>            foreground; the lock is held until the command ends
#   bash docker/run.sh --detach <cmd...>   detached container vla_run_<timestamp>; survives an SSH drop
#
# One GPU job at a time: the lock is flock on ~/vla_lab/.gpu.lock. If it is held, this prints
# "GPU busy" and exits 2 without starting anything.
# Detached runs: the lock is handed to a background watcher (setsid + nohup) that keeps it until
# the container exits, and the container's output goes to runs/logs/<container>.log.
# Env: VLA_IMAGE overrides the image tag.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"      # ~/vla_lab on the Thor
image="${VLA_IMAGE:-vla_lab:hf-5.23.0}"
lock="$root/.gpu.lock"

detach=0
if [ "${1:-}" = "--detach" ]; then detach=1; shift; fi
if [ $# -lt 1 ]; then
  echo "usage: bash docker/run.sh [--detach] <cmd...>" >&2
  exit 64
fi

# Take the lock on fd 9. Every child process inherits fd 9, so the lock lasts as long as
# this script or anything it started still holds it.
exec 9>>"$lock"
if ! flock -n 9; then
  echo "GPU busy" >&2
  exit 2
fi

mkdir -p "$root/hf_cache"
args=(
  --runtime nvidia --ipc=host --init
  --user "$(id -u):$(id -g)"
  -e HOME=/tmp -e HF_HOME=/hf_cache -e PYTHONUNBUFFERED=1
  # The host uid has no passwd entry in the image; getpass.getuser() (called when torchvision
  # imports torch._dynamo) reads these instead of failing with "getpwuid(): uid not found".
  -e USER="$(id -un)" -e LOGNAME="$(id -un)"
  -e VLA_IMAGE="$image"
  -v "$root:/workspace" -v "$root/hf_cache:/hf_cache"
  -w /workspace
)

if [ "$detach" -eq 0 ]; then
  docker run --rm "${args[@]}" "$image" "$@"
  exit $?
fi

name="vla_run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$root/runs/logs"
log="$root/runs/logs/$name.log"
docker run -d --name "$name" "${args[@]}" "$image" "$@" > /dev/null
# The watcher inherits fd 9 (the lock), streams the logs, and frees the lock only when the
# container has exited. setsid + nohup keep it alive when the SSH session ends.
setsid nohup bash -c '
  docker logs -f "$1" > "$2" 2>&1
  code="$(docker wait "$1" 2>/dev/null || echo unknown)"
  echo "[run.sh] container $1 exited with code $code at $(date -Iseconds)" >> "$2"
  docker rm "$1" > /dev/null 2>&1 || true
' _ "$name" "$log" < /dev/null > /dev/null 2>&1 &
echo "started $name (detached); log: runs/logs/$name.log"
