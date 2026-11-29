#!/usr/bin/env bash
# Train the baseline for several seeds in parallel, one per GPU, then evaluate each.
#   bash scripts/run_seeds.sh 1 2          (seed 1 on GPU 0, seed 2 on GPU 1)
# Needs $DATA (set by the launcher notebook). Run names: <date>_effb0_s<seed>.
set -u
DATE=${DATE:-$(date -u +%Y%m%d)}
OUT=${OUT:-/kaggle/working/outputs}
CONFIG=${CONFIG:-configs/baseline_effb0.yaml}
NGPU=$(nvidia-smi -L | wc -l)
WORKERS=$(( $(nproc) / ${#} )); [ "$WORKERS" -lt 1 ] && WORKERS=1

python -m keepr.make_pairs --root "$DATA" || exit 1

i=0
for s in "$@"; do
  run=${DATE}_effb0_s${s}
  gpu=$(( i % NGPU ))
  echo "seed $s -> GPU $gpu, run $run, log $OUT/$run.log"
  mkdir -p "$OUT"
  CUDA_VISIBLE_DEVICES=$gpu python -m keepr.train --config "$CONFIG" --set seed=$s run_name=$run \
    output_dir=$OUT data.image_root="$DATA" data.num_workers=$WORKERS > "$OUT/$run.log" 2>&1 &
  i=$((i + 1))
done
wait

for s in "$@"; do
  run=${DATE}_effb0_s${s}
  echo "===== $run ====="
  grep -E "^epoch|^best" "$OUT/$run.log" || tail -n 20 "$OUT/$run.log"
  python -m keepr.evaluate --pred "$OUT/$run/preds/${run}_test.csv" --val "$OUT/$run/preds/${run}_val.csv"
done
