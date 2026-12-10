"""Task 8: Grad-CAM maps, brightness/sharpness shortcut check and failure cases for the final model.

  python scripts/explain.py --ckpt <best.pt> --root $DATA --pairs data/processed/pairs.csv --out <dir>

Outputs (all on Phototriage TEST pairs):
  shortcut.json      does the model just pick the brighter / sharper / more colourful photo? Compares the
                     model with "brighter wins" etc., and splits accuracy by whether humans agreed with the cue.
  failures.csv       the 15 most confident wrong high-agreement pairs, with their cue differences
  cam_failures/*.png pair, Grad-CAM of each photo, model p and human vote, for each failure
  cam_correct/*.png  same for 6 confident correct pairs (what the model looks at when it is right)
Grad-CAM: gradient of the per-photo score s(x) w.r.t. the last conv feature map (EffB0 conv_head/bn2).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from keepr.models import build_model  # noqa: E402
from keepr.data import norm_stats  # noqa: E402


def cues(im):
    g = np.asarray(im.convert("L"), np.float32)
    lap = np.asarray(im.convert("L").filter(ImageFilter.FIND_EDGES), np.float32)
    hsv = np.asarray(im.convert("HSV"), np.float32)
    return dict(brightness=float(g.mean()), contrast=float(g.std()), sharpness=float(lap.var()), saturation=float(hsv[..., 1].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--pairs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n-fail", type=int, default=15)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); cfg = ck["cfg"]
    m = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}); m.load_state_dict(ck["model"]); m.eval()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); m.to(dev)
    tf = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), T.Normalize(*norm_stats(cfg["data"].get("norm", "imagenet")))])
    view = T.Compose([T.Resize(224), T.CenterCrop(224)])

    cache = {}
    def load(p):
        if p not in cache:
            im = ImageOps.exif_transpose(Image.open(Path(a.root) / p)).convert("RGB"); w, h = im.size; s = 256 / min(w, h)
            cache[p] = im.resize((round(w * s), round(h * s)), Image.BICUBIC) if s < 1 else im
        return cache[p]

    te = pd.read_csv(a.pairs, dtype={"pair_id": str, "series_id": str}); te = te[te.split == "test"].reset_index(drop=True)
    paths = sorted(set(te.img_a) | set(te.img_b))
    sc, cu = {}, {}
    with torch.no_grad():
        for i in range(0, len(paths), 128):
            ps = paths[i:i + 128]; x = torch.stack([tf(load(p)) for p in ps]).to(dev)
            sc.update(zip(ps, ((m.scorer(x) + m.scorer(torch.flip(x, [-1]))) / 2).tolist()))
    for p in paths: cu[p] = cues(view(load(p)))
    T_ = float(ck.get("temperature", 1.0) or 1.0)
    te["d"] = [sc[x] - sc[y] for x, y in zip(te.img_a, te.img_b)]
    te["p_a"] = 1 / (1 + np.exp(-te.d / T_)); te["pred_a"] = (te.d > 0).astype(int)
    te["correct"] = te.pred_a == te.label; te["hi"] = (te.vote_frac > .7) | (te.vote_frac < .3)
    for k in ("brightness", "contrast", "sharpness", "saturation"):
        te[f"d_{k}"] = [cu[x][k] - cu[y][k] for x, y in zip(te.img_a, te.img_b)]

    # shortcut check
    res = {"n_test": len(te), "n_hi": int(te.hi.sum()), "model_acc_hi": round(float(te.correct[te.hi].mean()), 4)}
    for k in ("brightness", "contrast", "sharpness", "saturation"):
        cue_a = (te[f"d_{k}"] > 0).astype(int)
        h = te.hi
        humans_follow = (cue_a == te.label)
        res[k] = dict(
            cue_rule_acc_hi=round(float(humans_follow[h].mean()), 4),               # "pick the brighter" vs humans
            model_follows_cue=round(float((te.pred_a == cue_a).mean()), 4),          # how often model picks the brighter
            humans_follow_cue=round(float(humans_follow.mean()), 4),
            model_acc_hi_when_humans_follow=round(float(te.correct[h & humans_follow].mean()), 4),
            model_acc_hi_when_humans_go_against=round(float(te.correct[h & ~humans_follow].mean()), 4),
            spearman_model_vs_cue=round(float(pd.Series(te.d).corr(te[f"d_{k}"], method="spearman")), 4))
    # does the cue still explain the model's choice once the human label is known? logistic fit
    from sklearn.linear_model import LogisticRegression
    X = np.c_[(te.label * 2 - 1), np.sign(te.d_brightness), np.sign(te.d_sharpness)]
    lr = LogisticRegression().fit(X, te.pred_a); res["logit_model_choice_on_[human, brighter, sharper]"] = [round(float(c), 3) for c in lr.coef_[0]]
    json.dump(res, open(out / "shortcut.json", "w"), indent=1); print(json.dumps(res, indent=1), flush=True)

    # Grad-CAM
    feats = {}
    bb = m.scorer.backbone; target = bb.bn2 if hasattr(bb, "bn2") else bb.conv_head
    target.register_forward_hook(lambda mod, i, o: feats.__setitem__("f", o))

    def cam(im):
        x = tf(im)[None].to(dev).requires_grad_(False)
        m.zero_grad(); s = m.scorer(x); f = feats["f"]; g, = torch.autograd.grad(s.sum(), f)
        c = F.relu((g.mean((2, 3), keepdim=True) * f).sum(1))[0]; c = c / (c.max() + 1e-8)
        return F.interpolate(c[None, None], size=(224, 224), mode="bilinear")[0, 0].detach().cpu().numpy()

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    def panel(r, path):
        fig, ax = plt.subplots(1, 4, figsize=(12, 3.3))
        for j, p in enumerate((r.img_a, r.img_b)):
            im = view(load(p)); ax[2 * j].imshow(im); ax[2 * j + 1].imshow(im); ax[2 * j + 1].imshow(cam(load(p)), cmap="jet", alpha=.45)
            ax[2 * j].set_title(f"{'A' if j == 0 else 'B'}  s={sc[p]:.2f}  bright={cu[p]['brightness']:.0f}", fontsize=8)
        for x in ax: x.axis("off")
        fig.suptitle(f"{r.pair_id}: humans prefer A {r.vote_frac:.0%}, model P(A)={r.p_a:.2f}", fontsize=9)
        fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)

    te["conf"] = np.maximum(te.p_a, 1 - te.p_a)
    fail = te[te.hi & ~te.correct].sort_values("conf", ascending=False).head(a.n_fail)
    good = te[te.hi & te.correct].sort_values("conf", ascending=False).head(6)
    cols = ["pair_id", "img_a", "img_b", "vote_frac", "p_a", "d_brightness", "d_contrast", "d_sharpness", "d_saturation"]
    fail[cols].to_csv(out / "failures.csv", index=False)
    for sub, df in (("cam_failures", fail), ("cam_correct", good)):
        (out / sub).mkdir(exist_ok=True)
        for k, r in enumerate(df.itertuples()):
            panel(r, out / sub / f"{k:02d}_{r.pair_id}.png")
    te[["pair_id", "vote_frac", "p_a", "correct", "hi"] + [c for c in te if c.startswith("d_")]].to_csv(out / "test_cues.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
