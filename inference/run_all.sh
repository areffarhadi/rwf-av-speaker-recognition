#!/usr/bin/env bash
# Full evaluation: clean, degraded test side and random missing modalities.
#   bash inference/run_all.sh MANIFEST.csv TRIALS.txt OUTDIR [media root] [MUSAN dir]
# GPUS="0 1" bash inference/run_all.sh ...  uses several GPUs. Finished parts are skipped. Without MUSAN the voice conditions are skipped.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; PY="${PYTHON:-python}"
M="$1"; T="$2"; O="$3"; ROOT="${4:-}"; MUSAN="${5:-}"
[ -n "$O" ] || { sed -n 2,4p "$0"; exit 1; }
mkdir -p "$O"; G=(${GPUS:-0}); N=${#G[@]}
step() {  # step NAME script args...
  local name="$1"; shift; local pids=()
  for i in "${!G[@]}"; do CUDA_VISIBLE_DEVICES=${G[$i]} "$PY" "$HERE/$1" "${@:2}" --shard $i/$N > "$O/${name}_$i.log" 2>&1 & pids+=($!); done
  for p in "${pids[@]}"; do wait $p || { echo "$name failed, see $O/${name}_*.log"; exit 1; }; done
  tail -qn 4 "$O"/${name}_*.log
}
step extract extract.py --manifest "$M" --out "$O/emb" --root "$ROOT"
step extract_degraded extract_degraded.py --manifest "$M" --trials "$T" --emb "$O/emb" --out "$O/emb_deg" --root "$ROOT" ${MUSAN:+--musan "$MUSAN"}
"$PY" "$HERE/score_all.py" --manifest "$M" --emb "$O/emb" --emb-deg "$O/emb_deg" --trials "$T" --out "$O/results_all" --name "$(basename "$O")"
