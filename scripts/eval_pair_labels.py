"""Score a checkpoint on hand pair labels from scripts/label_pairs.py (laptop only, aggregates only).
Clear pairs (L/R): accuracy, and how often the model commits (P >= 0.6 after temperature T).
Ties (T): how often the model says "Not sure" (P < 0.6), the app's rule.
  python scripts/eval_pair_labels.py --ckpt <best.pt> --labels %USERPROFILE%/keepr_private/pair_labels.csv
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adapt_bursts import Imgs, score_paths  # noqa: E402
from keepr.models import build_model  # noqa: E402


def evaluate(s, lab, T=0.781, thr=0.6, bursts=None):
    d = lab if bursts is None else lab[lab.burst.isin(bursts)]
    p = 1 / (1 + np.exp(-(np.array([s[l] for l in d.left]) - np.array([s[r] for r in d.right])) / T))
    clear = d.label.isin(["L", "R"]).to_numpy(); left = (d.label == "L").to_numpy(); tie = (d.label == "T").to_numpy()
    sure = np.maximum(p, 1 - p) >= thr
    return {"clear_pairs": int(clear.sum()), "clear_acc": round(float(((p > 0.5) == left)[clear].mean()), 3) if clear.any() else None,
            "clear_committed": round(float(sure[clear].mean()), 3) if clear.any() else None,
            "clear_acc_when_committed": round(float(((p > 0.5) == left)[clear & sure].mean()), 3) if (clear & sure).any() else None,
            "ties": int(tie.sum()), "ties_not_sure": round(float((~sure)[tie].mean()), 3) if tie.any() else None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--temp", type=float, default=0.781); ap.add_argument("--out")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); cfg = ck["cfg"]
    m = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}); m.load_state_dict(ck["model"]); m.eval()
    lab = pd.read_csv(a.labels); lab = lab[lab.label != "S"].drop_duplicates(["left", "right"], keep="last")
    s = score_paths(m, sorted(set(lab.left) | set(lab.right)), Imgs(), cfg["data"].get("norm", "imagenet"))
    r = {"ckpt": Path(a.ckpt).name, **evaluate(s, lab, a.temp)}
    print(json.dumps(r, indent=1))
    if a.out: Path(a.out).write_text(json.dumps(r, indent=1))
