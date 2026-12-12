"""Closed-eye rules on the 194 hand-labelled faces (D45). No images needed: joins the hand labels
(results/face_check/face_check.csv) with the EAR and eyeBlink values logged per face in D20
(results/face_labels/face_labels.csv). Thresholds are the D20 fits on CEW/CelebA, not tuned here.

    python scripts/eye_rule_check.py  ->  results/face_check/eye_rules.json
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EAR_OPEN, BLINK_CLOSED, SHARP_MIN = 0.2042, 1 - 0.7128, 116.8

check = pd.read_csv(ROOT / "results/face_check/face_check.csv")
labels = pd.read_csv(ROOT / "results/face_labels/face_labels.csv")
d = check[check.not_face != 1].merge(labels[["face_id", "ear", "blink", "blur_var"]], on="face_id")
d = d[d.eyes_open.isin([0, 1])]
closed = d.eyes_open.to_numpy() == 0
ear, blink = d.ear.to_numpy() < EAR_OPEN, d.blink.to_numpy() >= BLINK_CLOSED
rules = {"ear": ear, "blink": blink, "ear_and_blink": ear & blink, "ear_or_blink": ear | blink}


def row(flag, m):
    f, c = flag[m], closed[m]
    return {"flags": int(f.sum()), "true_closed": int((f & c).sum()), "false_flags": int((f & ~c).sum()),
            "missed_closed": int((~f & c).sum()), "balanced_acc": round(float((f[c].mean() + (~f)[~c].mean()) / 2), 3)}


everyone = np.ones(len(d), bool)
sharp = d.blur_var.to_numpy() >= SHARP_MIN  # the faces the app checks (blurred ones are skipped)
dropped = ear & ~blink
out = {
    "n": int(len(d)), "closed": int(closed.sum()),
    "thresholds": {"ear_open": EAR_OPEN, "blink_closed": round(BLINK_CLOSED, 4), "source": "D20 fit on CEW/CelebA"},
    "all_faces": {k: row(v, everyone) for k, v in rules.items()},
    "sharp_faces": {"n": int(sharp.sum()), "closed": int((closed & sharp).sum()), **{k: row(v, sharp) for k, v in rules.items()}},
    "ear_flags_dropped_by_and": {"n": int(dropped.sum()), "were_truly_closed": int((dropped & closed).sum())},
    "open_faces_flagged_by_ear": {f"smile_{v}": round(float(ear[~closed & (d.smile.to_numpy() == v)].mean()), 3) for v in (0, 1)},
}
(ROOT / "results/face_check/eye_rules.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
