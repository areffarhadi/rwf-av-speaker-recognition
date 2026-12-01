#!/usr/bin/env bash
# Identification: train the probes and the RWF-ID gate for three seeds and evaluate.
#   bash identification/run.sh MANIFEST.csv EMB_DIR OUTDIR
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; PY="${PYTHON:-python}"; M="$1"; E="$2"; O="$3"
[ -n "$O" ] || { sed -n 2,3p "$0"; exit 1; }
for s in 0 1 2; do "$PY" "$HERE/train.py" --manifest "$M" --emb "$E" --out "$O/models" --seed $s --steps probes,dedicated,gate; done
"$PY" "$HERE/evaluate.py" --manifest "$M" --emb "$E" --models "$O/models" --out "$O/results"
