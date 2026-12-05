#!/usr/bin/env bash
# D25 named job sets, so the laptop push command needs no nested quoting:
#   python scripts/kaggle_run/push.py --slug <slug> --ref <commit> --dataset hamxa296/phototriage-keepr \
#     --setup "bash scripts/r3.sh setup" --job "A=bash scripts/r3_jobs.sh <setA>" --job "B=bash scripts/r3_jobs.sh <setB>"
set -uo pipefail
R="bash scripts/r3.sh run"
FKD="env CONFIG=configs/featkd_effb0.yaml bash scripts/r3.sh run"
TINY="model.backbone=hfclip:wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M data.norm=clip train.lr=5.0e-5"
MC2="model.backbone=openclip:MobileCLIP2-S0:dfndr2b data.norm=unit train.lr=5.0e-5"
D=20261205
case "$1" in
  # D27: re-evaluate committed baseline checkpoints (no training): Qurat's 4-epoch seed 0 as is, then all
  # three 4-epoch baseline seeds with flip TTA so the baseline is compared like for like with the D25 student
  base_eval)
    B=results/baseline_effb0
    $R 20261204_effb0_s0e4 0 --predict-from $B/20261204_effb0_s0e4/best.pt
    $R 20261204_effb0_s0e4_tta 0 eval.tta=true --predict-from $B/20261204_effb0_s0e4/best.pt
    $R 20261129_effb0_s1_tta 1 eval.tta=true --predict-from $B/20261129_effb0_s1/best.pt
    $R 20261129_effb0_s2_tta 2 eval.tta=true --predict-from $B/20261129_effb0_s2/best.pt ;;
  # round 3a, seed 1: CLIP-L/14 teacher; CLIP-B/16 teacher, then the small CLIP students fine-tuned directly
  fkd_l14_s1)  $FKD ${D}_effb0fkd_l14_s1 1 ;;
  fkd_b16_small_s1)
    $FKD ${D}_effb0fkd_b16_s1 1 "train.feat_kd.teachers=[clip_b16]"
    $R ${D}_tinyclip8m_s1 1 $TINY ;;   # MobileCLIP2-S0 (11.4M, over budget) dropped: GPU quota (5 Dec)
  # round 3b: seeds 0 and 2 of the CLIP-L/14 student (3-seed confirmation), flip TTA at eval
  fkd_l14_s0)  $FKD ${D}_effb0fkd_l14_s0 0 eval.tta=true ;;
  fkd_l14_s2)  $FKD ${D}_effb0fkd_l14_s2 2 eval.tta=true ;;
  # two teachers in one student (UNIC-style), seed 1; second teacher from the probe
  fkd_l14_siglip_s1) $FKD ${D}_effb0fkd_l14sig_s1 1 eval.tta=true "train.feat_kd.teachers=[clip_l14,siglip2_so400m]" ;;
  # CLIP-L/14 + the 2,555 unlabelled official-test photos in stage 1
  fkd_l14_extra_s1) $FKD ${D}_effb0fkd_l14x_s1 1 eval.tta=true "train.feat_kd.extra_images=[\"**/test_imgs/*.JPG\"]" ;;
  # round 3a v4 (after the probe, D25): best teachers are SigLIP2-SO400M and CLIP-L/14 + SigLIP2 (val hi 0.83);
  # MobileCLIP2-S0 frozen already gets val hi 0.76, so fine-tune it and TinyCLIP-8M end to end.
  fkd2_s1)     $FKD ${D}_effb0fkd_l14sig_s1 1 eval.tta=true "train.feat_kd.teachers=[clip_l14,siglip2_so400m]" ;;
  sig_small_s1)
    $FKD ${D}_effb0fkd_sig_s1 1 eval.tta=true "train.feat_kd.teachers=[siglip2_so400m]"
    $R ${D}_mobileclip2s0_s1 1 $MC2 eval.tta=true
    $R ${D}_tinyclip8m_s1 1 $TINY eval.tta=true ;;
  # round 3b candidates (pick after r3a v4): 3-seed confirmation and MobileCLIP2-S0 + two-teacher KD
  fkd2_s0)     $FKD ${D}_effb0fkd_l14sig_s0 0 eval.tta=true "train.feat_kd.teachers=[clip_l14,siglip2_so400m]" ;;
  fkd2_s2)     $FKD ${D}_effb0fkd_l14sig_s2 2 eval.tta=true "train.feat_kd.teachers=[clip_l14,siglip2_so400m]" ;;
  mc2_s0s2)
    $R ${D}_mobileclip2s0_s0 0 $MC2 eval.tta=true
    $R ${D}_mobileclip2s0_s2 2 $MC2 eval.tta=true ;;
  mc2kd2_s1)   $FKD ${D}_mc2fkd_l14sig_s1 1 $MC2 eval.tta=true train.feat_kd.pretrain_lr=1.0e-4 "train.feat_kd.teachers=[clip_l14,siglip2_so400m]" ;;
  mc2kd2_s0)   $FKD ${D}_mc2fkd_l14sig_s0 0 $MC2 eval.tta=true train.feat_kd.pretrain_lr=1.0e-4 "train.feat_kd.teachers=[clip_l14,siglip2_so400m]" ;;
  mc2kd2_s2)   $FKD ${D}_mc2fkd_l14sig_s2 2 $MC2 eval.tta=true train.feat_kd.pretrain_lr=1.0e-4 "train.feat_kd.teachers=[clip_l14,siglip2_so400m]" ;;
  # TinyCLIP-8M (under the 10M budget) + two-teacher KD (hamza, 5 Dec: can TinyCLIP be taught to beat MobileCLIP2?)
  tinykd2_s1)  $FKD ${D}_tinyfkd_l14sig_s1 1 $TINY eval.tta=true train.feat_kd.pretrain_lr=1.0e-4 "train.feat_kd.teachers=[clip_l14,siglip2_so400m]" ;;
  *) echo "unknown job set $1"; exit 2 ;;
esac
