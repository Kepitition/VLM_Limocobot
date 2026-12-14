#!/usr/bin/env bash
# Copy paths from the Thor's ~/vla_lab/ back to the same place in this repo on the laptop.
#
# Usage (laptop, Git Bash): bash tools/pull_from_thor.sh <path under vla_lab> [more paths...]
#   e.g. bash tools/pull_from_thor.sh runs/smoke/qwen3.5-9b_nothink/20261119_140000
# Paths must be relative to vla_lab/ and must not contain "..".
# Env: THOR_HOST (default: thor), THOR_DIR (default: vla_lab, relative to the remote home).
set -euo pipefail

host="${THOR_HOST:-thor}"
remote_dir="${THOR_DIR:-vla_lab}"
repo="$(cd "$(dirname "$0")/.." && pwd)"

if [ $# -lt 1 ]; then
  echo "usage: bash tools/pull_from_thor.sh <path under vla_lab> [more paths...]" >&2
  exit 64
fi

for p in "$@"; do
  case "$p" in
    /*|*..*|"") echo "refusing path '$p': give a path relative to vla_lab/ without '..'" >&2; exit 64 ;;
  esac
  p="${p%/}"
  q="$(printf '%q' "$p")"
  ssh -o BatchMode=yes "$host" "cd ~/$remote_dir && test -e $q && tar -czf - -- $q" \
    | tar -xzf - -C "$repo"
  echo "pulled $host:~/$remote_dir/$p -> $repo/$p"
done
