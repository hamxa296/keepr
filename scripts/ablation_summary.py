"""Task 4 ablation table: one change at a time vs the 4-epoch EffB0 baseline, 3 seeds each.

Val all-pairs accuracy = best epoch's val_acc in log.csv (this is how best.pt is chosen, D5/D22),
so seeds that only have a log.csv (Qurat's 9 Dec reruns) can be compared with the others.
Test/val high-agreement need metrics.json, which only some seeds have; those columns use the
seeds that have it and say how many. Writes results/ablations/summary.csv.
"""
import csv, json, statistics as st
from pathlib import Path

R = Path("results")
FACTORS = {
    "Baseline EffB0, 224 px, hard labels, independent aug (D27)": [
        "baseline_effb0/20261204_effb0_s0e4", "baseline_effb0/20261129_effb0_s1", "baseline_effb0/20261129_effb0_s2"],
    "Backbone: EfficientNet-B2 (7.7M)": [
        "ablations/20261209_effb2_s0", "ablations/20261205_effb2_s1", "ablations/20261209_effb2_s2"],
    "Input size: 288 px": [
        "ablations/20261209_effb0_288_s0", "ablations/20261205_effb0_288_s1", "ablations/20261209_effb0_288_s2"],
    "Augmentation: shared crop/flip per pair": [
        "ablations/20261209_effb0_shared_s0", "ablations/20261205_effb0_shared_s1", "ablations/20261209_effb0_shared_s2"],
    "Loss: soft labels (vote fraction)": [
        "ablations/20261205_effb0_soft_s0", "ablations/20261205_effb0_soft_s1", "ablations/20261205_effb0_soft_s2"],
    "Teacher: CLIP-L + SigLIP2 feature KD (D25)": [
        "r3b/20261205_effb0fkd_l14sig_s0", "r3a/20261205_effb0fkd_l14sig_s1", "r3b/20261205_effb0fkd_l14sig_s2"],
}


def val_all(run: Path) -> float:
    return max(float(r["val_acc"]) for r in csv.DictReader(open(run / "log.csv")))


def metrics(run: Path):
    for m in (run / "metrics.json", run / "eval" / "metrics.json", *run.glob("preds/eval_*/metrics.json")):
        if m.exists():
            j = json.load(open(m))
            return j["val_raw"]["accuracy_high_agreement"], j["raw"]["accuracy_high_agreement"], j["raw"]["ece"]
    return None


def ms(xs):
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else float("nan"))


rows = []
for name, runs in FACTORS.items():
    va = [val_all(R / r) for r in runs]
    mets = [m for m in (metrics(R / r) for r in runs) if m]
    m_va, s_va = ms(va)
    row = dict(factor=name, runs=" ".join(runs), val_all=[round(v, 3) for v in va],
               val_all_mean=round(m_va, 3), val_all_sd=round(s_va, 3), n_metrics=len(mets))
    if mets:
        for i, k in enumerate(["val_hi", "test_hi", "test_ece_raw"]):
            m, s = ms([x[i] for x in mets])
            row[k + "_mean"], row[k + "_sd"] = round(m, 3), round(s, 3)
    rows.append(row)
    print(row)

keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
with open(R / "ablations" / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
