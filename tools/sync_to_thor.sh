#!/usr/bin/env bash
# Copy this repo (vla_lab/) from the laptop to the Thor's ~/vla_lab/ as tar over SSH.
#
# Usage (laptop, Git Bash, from anywhere): bash tools/sync_to_thor.sh
#
# - Excludes .git, runs, hf_cache (and caches).
# - Never deletes anything on the Thor: tar only adds or overwrites files.
# - Adds SYNC_INFO.json (laptop git commit + number of uncommitted files) so a
#   run on the Thor can record which code it ran. The file is generated into a
#   temp dir, not into the working tree.
# Env: THOR_HOST (default: thor), THOR_DIR (default: vla_lab, relative to the remote home).
set -euo pipefail

host="${THOR_HOST:-thor}"
remote_dir="${THOR_DIR:-vla_lab}"
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"

commit="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
dirty="$(git status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
printf '{"commit": "%s", "dirty_files": %s, "synced_at": "%s"}\n' \
  "$commit" "${dirty:-0}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$tmp/SYNC_INFO.json"

# Anchored excludes (./name) so only the top-level folders are skipped.
tar -czf - \
  --exclude=./.git --exclude=./runs --exclude=./hf_cache \
  --exclude=__pycache__ --exclude=.pytest_cache \
  . -C "$tmp" SYNC_INFO.json \
  | ssh -o BatchMode=yes "$host" "mkdir -p ~/$remote_dir && tar -xzf - -C ~/$remote_dir"

echo "synced $repo -> $host:~/$remote_dir (commit ${commit:0:7}, ${dirty:-0} uncommitted files)"
