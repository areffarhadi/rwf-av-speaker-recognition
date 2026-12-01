#!/usr/bin/env bash
# Verification training, from embeddings to the files read by the inference scripts.
#   bash training/run_training.sh MANIFEST.csv MEDIA_ROOT WORKDIR NOISE_DIR
# NOISE_DIR: 16 kHz noise wav files that are not used for testing. SEEDS="1 2 3" and WEIGHTS=weights can be set.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; INF="$HERE/../inference"; PY="${PYTHON:-python}"
M="$1"; ROOT="$2"; O="$3"; NOISE="$4"; W="${WEIGHTS:-$HERE/../weights}"
[ -n "$NOISE" ] || { sed -n 2,4p "$0"; exit 1; }
mkdir -p "$O"
"$PY" "$INF/extract.py" --manifest "$M" --root "$ROOT" --out "$O/emb"
"$PY" "$HERE/make_split.py" --manifest "$M" --emb "$O/emb" --out "$O/split"
"$PY" "$INF/extract_degraded.py" --protocol dev --manifest "$M" --root "$ROOT" --trials "$O/split/dev_fit.txt" "$O/split/dev_select.txt" \
      --emb "$O/emb" --out "$O/emb_dev_deg" --noise-dir "$NOISE" --babble-manifest "$O/split/backbone_train.csv"
for p in fv gf gv; do
  "$PY" "$HERE/train_bimodal.py" --pair $p --manifest "$O/split/backbone_train.csv" --emb "$O/emb" --select "$O/split/dev_select.txt" --out "$W"
done
base=--baselines
for s in ${SEEDS:-1 2 3}; do
  "$PY" "$HERE/train_backbone.py" --manifest "$O/split/backbone_train.csv" --emb "$O/emb" --select "$O/split/dev_select.txt" --seed $s --out "$W"
  "$PY" "$HERE/train_fusion.py" --manifest "$M" --emb "$O/emb" --emb-deg "$O/emb_dev_deg" --fit "$O/split/dev_fit.txt" --select "$O/split/dev_select.txt" \
        --weights "$W" --seed $s $base
  base=
done
