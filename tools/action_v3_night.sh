#!/usr/bin/env bash
# Overnight master-prompt job on data/action_v3 (2026-12-09). Run on the Thor host from ~/vla_lab:
#   setsid nohup bash tools/action_v3_night.sh > runs/action_v3_night.log 2>&1 < /dev/null &
# Dry run (2 items per run, separate folders):  LIMIT=2 bash tools/action_v3_night.sh
#
# 1. Qwen3.5-9B, thinking off, all 558 items: M1, M1-open, M2, M1-strict, M1-object, M1-aliases, M2-strict
# 2. score them (motion accuracy, then search) and pick the best
# 3. renders for step 1: one HTML + one MP4 per prompt, one side-by-side HTML of all seven
# 4. the best prompt with thinking on, every 2nd keyframe (279 items)
# 5. the best prompt on Qwen3.8-27B, thinking off, every 2nd keyframe
# 6. final scores and a comparison page (best / think / 27B)
set -u
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"                    # ffmpeg for the MP4s
SUFFIX=""; LIMIT_ARGS=()
if [ -n "${LIMIT:-}" ]; then SUFFIX="_dry"; LIMIT_ARGS=(--limit "$LIMIT"); fi
OUT=runs/action_v3$SUFFIX; VIZ=runs/action_v3_viz$SUFFIX
mkdir -p "$OUT/logs" "$VIZ"
DATA=data/action_v3
VIZ_ARGS=(--objects $DATA/objects.json --frame-info $DATA/frame_labels.json)

declare -A PROMPT=([M1]=master_action_v1 [M1-open]=master_action_open_v1 [M2]=master_action_phase_v1
                   [M1-strict]=master_action_strict_v1 [M1-object]=master_action_object_v1
                   [M1-aliases]=master_action_aliases_v1 [M2-strict]=master_action_phase_strict_v1)
NAMES=(M1 M1-open M2 M1-strict M1-object M1-aliases M2-strict)

log() { echo "$(date -Is) $*"; }
manifest() {  # name half? -> test list
  local m2=""; [[ $1 == M2* ]] && m2="_m2"
  if [ "$2" = half ]; then echo "configs/action_v3${m2}_half.jsonl"
  elif [ -n "$m2" ]; then echo "configs/action_v3_m2.jsonl"
  else echo "$DATA/manifest.jsonl"; fi
}
rundir() { ls -d "$OUT/$1"/*/* 2>/dev/null | tail -1; }
run() {  # run NAME BASE_NAME MODEL MODE HALF?
  local name=$1 base=$2 model=$3 mode=$4 half=${5:-}
  local extra=(); [ "$base" = M1-object ] && extra=(--point-on object)
  until flock -n "$HOME/vla_lab/.gpu.lock" true; do log "GPU busy, waiting"; sleep 60; done
  log "start $name ($model $mode, ${PROMPT[$base]}, $(manifest "$base" "$half"))"
  bash docker/run.sh python -m vlm.run_grounding --model "$model" --mode "$mode" --seeds 0 --images $DATA/images \
      --manifest "$(manifest "$base" "$half")" --prompt "prompts/${PROMPT[$base]}.txt" --answer-format master \
      --out "$OUT/$name" "${extra[@]}" "${LIMIT_ARGS[@]}" > "$OUT/logs/$name.log" 2>&1 || log "FAILED $name (see $OUT/logs/$name.log)"
  local d; d=$(rundir "$name")
  [ -n "$d" ] && python3 -m vlm.locate "$d" --frames $DATA/frames.jsonl --data-root $DATA --method auto | tail -1
  log "done $name"
}
score() {  # score OUTFILE NAME...
  local out=$1; shift
  local args=(); for n in "$@"; do d=$(rundir "$n"); [ -n "$d" ] && args+=(--run "$n=$d"); done
  python3 -m tools.action_v3 score "${args[@]}" --ref "$1" --out "$out" > /dev/null && log "scores -> $out"
}

# 1-2
for n in "${NAMES[@]}"; do run "$n" "$n" qwen3.5-9b nothink; done
score "$OUT/score_9b.json" "${NAMES[@]}"
BEST=$(python3 -c "
import json, sys; sys.path.insert(0, '.')
from tools.action_v3 import pick_best
print(pick_best(json.load(open('$OUT/score_9b.json'))['runs']))")
log "best 9B prompt: $BEST"; echo "$BEST" > "$OUT/best.txt"

# 3
dirs=(); for n in "${NAMES[@]}"; do d=$(rundir "$n"); [ -n "$d" ] && dirs+=("$d"); done
python3 -m tools.viz html "${dirs[@]}" --labels "${NAMES[@]}" "${VIZ_ARGS[@]}" --title "action_v3: 9B prompts side by side" \
    --out "$VIZ/compare_9b.html" | tail -1
for n in "${NAMES[@]}"; do
  d=$(rundir "$n"); [ -z "$d" ] && continue
  python3 -m tools.viz html "$d" --labels "$n" "${VIZ_ARGS[@]}" --title "action_v3: $n (9B)" --out "$VIZ/$n.html" | tail -1
  python3 -m tools.viz video "$d" --labels "$n" "${VIZ_ARGS[@]}" --fps 3 --out "$VIZ/$n.mp4" | tail -1
done
log "9B renders done"

# 4-5
run "$BEST-think" "$BEST" qwen3.5-9b think half
run "$BEST-27b" "$BEST" qwen3.8-27b nothink half

# 6
others=(); for n in "${NAMES[@]}"; do [ "$n" != "$BEST" ] && others+=("$n"); done
score "$OUT/score_all.json" "$BEST" "${others[@]}" "$BEST-think" "$BEST-27b"
dirs=(); labels=(); for n in "$BEST" "$BEST-think" "$BEST-27b"; do d=$(rundir "$n"); [ -n "$d" ] && dirs+=("$d") && labels+=("$n"); done
python3 -m tools.viz html "${dirs[@]}" --labels "${labels[@]}" "${VIZ_ARGS[@]}" --manifest "$(manifest "$BEST" half)" \
    --title "action_v3: $BEST, 9B vs 9B thinking vs 27B (every 2nd keyframe)" --out "$VIZ/compare_best.html" | tail -1
for n in "$BEST-think" "$BEST-27b"; do
  d=$(rundir "$n"); [ -z "$d" ] && continue
  python3 -m tools.viz html "$d" --labels "$n" "${VIZ_ARGS[@]}" --title "action_v3: $n" --out "$VIZ/$n.html" | tail -1
  python3 -m tools.viz video "$d" --labels "$n" "${VIZ_ARGS[@]}" --fps 3 --out "$VIZ/$n.mp4" | tail -1
done
log "all done"
