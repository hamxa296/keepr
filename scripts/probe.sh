#!/usr/bin/env bash
# D25 step 1, teacher probe on Kaggle T4 x2. Pushed with:
#   python scripts/kaggle_run/push.py --slug keepr-probe --ref <commit> --dataset hamxa296/phototriage-keepr \
#     --setup "bash scripts/probe.sh setup" --job "A=bash scripts/probe.sh A" --job "B=bash scripts/probe.sh B"
# A and B extract features in parallel (one GPU each); B then waits for A and trains the heads.
set -uo pipefail
OUT=/kaggle/working/probe_feats
mkdir -p $OUT
case "$1" in
  setup)
    pip install -q open_clip_torch 2>&1 | tail -2
    python -m keepr.make_pairs --root "$DATA" ;;
  A)
    python -m keepr.probe extract --root "$DATA" --out $OUT \
      --backbones effb0 mobileclip2_s0 tinyclip_8m clip_b16 clip_l14 dfn_l14
    touch $OUT/A_DONE ;;
  B)
    python -m keepr.probe extract --root "$DATA" --out $OUT \
      --backbones siglip2_b16 dinov2_b14 dinov2_l14 siglip2_so400m
    while [ ! -f $OUT/A_DONE ]; do sleep 20; done
    python -m keepr.probe heads --feats $OUT --out /kaggle/working/probe ;;
esac
