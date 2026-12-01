#!/usr/bin/env bash
# Tracker rows 27 + 28: heads on cached frozen features, CPU only (decisions D13).
#   bash scripts/run_feat_heads.sh <phototriage_root> <keepr-feats folder> [YYYYMMDD]
# Builds pairs.csv if missing, trains {CLIP, EffB0} x {linear, mlp} x seeds 0-2, scores every run
# with keepr.evaluate (T fitted on val), and prints mean ± std next to the fine-tuned baseline.
# Outputs: outputs/feat_heads/<run>/..., outputs/feat_heads/summary.csv, feat_heads.zip.
set -euo pipefail
DATA=${1:?phototriage root}; FEATS=${2:?keepr-feats folder}; DATE=${3:-$(date +%Y%m%d)}
OUT=outputs/feat_heads
[ -f data/processed/pairs.csv ] || python -m keepr.make_pairs --root "$DATA" --out data/processed/pairs.csv

for spec in "clip_vitb16_head:clipb16head" "effb0_head:effb0head"; do
  cfg=${spec%%:*}; tag=${spec##*:}
  for head in linear mlp; do
    python -m keepr.feat_head --config "configs/$cfg.yaml" --feats-dir "$FEATS" --seeds 0 1 2 \
      --set output_dir=$OUT run_name=${DATE}_${tag}_${head} model.head=$head
  done
done

for d in "$OUT"/*_s[0-9]; do
  r=$(basename "$d")
  python -m keepr.evaluate --pred "$d/preds/${r}_test.csv" --val "$d/preds/${r}_val.csv" --out "$d/eval" > "$d/eval.txt"
done

python -m keepr.summarize "$OUT" results/baseline_effb0 --out "$OUT/summary.csv"
# Small files only (no head.pt is >2 MB), for sharing back: preds, metrics, plots, logs.
ZIP=$(realpath -m "${ZIP:-feat_heads.zip}")   # on Kaggle: ZIP=/kaggle/working/feat_heads.zip
(cd outputs && zip -qr "$ZIP" feat_heads)
echo "wrote $ZIP"
