#!/usr/bin/env bash
# D25 round-3 training job on Kaggle: one run = train + evaluate, outputs in /kaggle/working/outputs/<run>.
#   bash scripts/r3.sh setup
#   bash scripts/r3.sh run <run_name> <seed> [--set overrides...]
# Several runs can be chained in one job with &&. Pushed with scripts/kaggle_run/push.py (D4).
set -uo pipefail
case "$1" in
  setup)
    pip install -q open_clip_torch 2>&1 | tail -2
    python -m keepr.make_pairs --root "$DATA" ;;
  run)
    RUN=$2; SEED=$3; shift 3
    OUT=/kaggle/working/outputs/$RUN
    python -m keepr.train --config ${CONFIG:-configs/baseline_effb0.yaml} --set run_name=$RUN seed=$SEED \
      output_dir=/kaggle/working/outputs data.image_root="$DATA" "$@" \
    && python -m keepr.evaluate --pred $OUT/preds/${RUN}_test.csv --val $OUT/preds/${RUN}_val.csv --out $OUT/eval \
    ; rm -f $OUT/last.pt $OUT/kd_pretrain.pt   # keep best.pt only (output size)
    ;;
esac
