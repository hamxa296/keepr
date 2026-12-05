#!/usr/bin/env bash
# D25 step 1, teacher probe. GPU budget version (5 Dec, ~6 GPU h left): the GPU kernel only extracts
# features (jobs A and B, one T4 each); the heads run in a separate CPU-only kernel (no GPU quota).
#   GPU: python scripts/kaggle_run/push.py --slug keepr-probe --ref <commit> --dataset hamxa296/phototriage-keepr \
#          --setup "bash scripts/probe.sh setup" --job "A=bash scripts/probe.sh A" --job "B=bash scripts/probe.sh B"
#   CPU: python scripts/kaggle_run/push.py --slug keepr-probe-heads --ref <commit> --no-gpu \
#          --dataset hamxa296/phototriage-keepr --kernel-source hamxa296/keepr-probe \
#          --setup "bash scripts/probe.sh setup" --job "H=bash scripts/probe.sh heads"
set -uo pipefail
OUT=/kaggle/working/probe_feats
mkdir -p $OUT
case "$1" in
  setup)
    pip install -q open_clip_torch 2>&1 | tail -2
    python -m keepr.make_pairs --root "$DATA" ;;
  A)
    python -m keepr.probe extract --root "$DATA" --out $OUT \
      --backbones clip_l14 clip_b16 mobileclip2_s0 tinyclip_8m ;;
  B)
    python -m keepr.probe extract --root "$DATA" --out $OUT \
      --backbones siglip2_so400m dinov2_l14 siglip2_b16 ;;
  heads)
    F=$(dirname "$(find /kaggle/input -name 'clip_l14_flip.npy' | head -1)")
    echo "features in $F"
    python -m keepr.probe heads --feats "$F" --out /kaggle/working/probe \
      --combos clip_l14+dinov2_l14 siglip2_so400m+dinov2_l14 clip_l14+siglip2_so400m clip_b16+dinov2_l14 ;;
esac
