#!/usr/bin/env bash
# Clean evaluation of a new dataset: raw media -> embeddings -> tables for the seven modality situations.
#   bash inference/run.sh MANIFEST.csv TRIALS.txt OUTDIR [media root]
# GPUS="0 1" bash inference/run.sh ...  uses several GPUs. Safe to re-run: finished files are skipped.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; PY="${PYTHON:-python}"
M="$1"; T="$2"; O="$3"; ROOT="${4:-}"
[ -n "$O" ] || { sed -n 2,4p "$0"; exit 1; }
mkdir -p "$O"; G=(${GPUS:-0}); N=${#G[@]}; pids=()
for i in "${!G[@]}"; do
  CUDA_VISIBLE_DEVICES=${G[$i]} "$PY" "$HERE/extract.py" --manifest "$M" --out "$O/emb" --root "$ROOT" --shard $i/$N > "$O/extract_$i.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait $p || { echo "extraction failed, see $O/extract_*.log"; exit 1; }; done
tail -qn 3 "$O"/extract_*.log
"$PY" "$HERE/score.py" --manifest "$M" --emb "$O/emb" --trials "$T" --out "$O/results" --name "$(basename "$O")"
