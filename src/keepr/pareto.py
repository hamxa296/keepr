"""Pareto plot: accuracy vs size and CPU latency for every design we tried (tracker task 9).

    python -m keepr.pareto time    # times each backbone on this CPU -> results/pareto/latency.csv
    python -m keepr.pareto plot    # table + plots -> results/pareto/

Accuracy = test high-agreement pair accuracy (the paper metric), copied from results/ (source in each row).
Latency = median ms per photo, batch 1, fp32 PyTorch on CPU, random weights (latency doesn't depend on
weight values, so no downloads). Ensembles cost the sum of their members. The browser INT8 number for the
shipped model is in the app (63 ms/photo); this CPU number is for comparing designs on one machine.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

OUT = Path("results/pareto")

# backbone key -> (timm/openclip/hfclip name, input px)
BACKBONES = {
    "effb0_224": ("efficientnet_b0", 224),
    "effb0_288": ("efficientnet_b0", 288),
    "effb2_224": ("efficientnet_b2", 224),
    "mc2s0_224": ("openclip:MobileCLIP2-S0:dfndr2b", 224),
    "tinyclip8m_224": ("hfclip:wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M", 224),
    "clipb16_224": ("openclip:ViT-B-16:openai", 224),
}

# name, family, params (M), test hi-agree acc, std (or ''), backbone cost (keys, summed), source
DESIGNS = [
    ("Fine-tuned EffB0 (baseline, 3 seeds)", "EffB0 fine-tune", 5.3, 0.714, 0.019, ["effb0_224"], "D27, results_sheet.csv"),
    ("+ soft labels (3 seeds)", "EffB0 fine-tune", 5.3, 0.717, 0.004, ["effb0_224"], "D23"),
    ("+ soft + shared aug, 6 ep (3 seeds)", "EffB0 fine-tune", 5.3, 0.719, 0.016, ["effb0_224"], "D23"),
    ("+ shared pair aug (s1)", "EffB0 fine-tune", 5.3, 0.738, "", ["effb0_224"], "D16"),
    ("+ 288 px input (s1)", "EffB0 fine-tune", 5.3, 0.721, "", ["effb0_288"], "D16"),
    ("+ middle fine-tune (s1)", "EffB0 fine-tune", 5.3, 0.669, "", ["effb0_224"], "D23"),
    ("+ gentle fine-tune (s1)", "EffB0 fine-tune", 5.3, 0.600, "", ["effb0_224"], "D16"),
    ("EffB2 fine-tune (s1)", "EffB2 fine-tune", 7.7, 0.707, "", ["effb2_224"], "D23"),
    ("EffB2 + soft labels (s1)", "EffB2 fine-tune", 7.7, 0.659, "", ["effb2_224"], "D23"),
    ("Frozen EffB0 + linear (3 seeds)", "Frozen features", 5.3, 0.734, "", ["effb0_224"], "D13"),
    ("Frozen EffB0 + MLP (3 seeds)", "Frozen features", 5.6, 0.699, "", ["effb0_224"], "D13"),
    ("Frozen CLIP B/16 + linear (3 seeds)", "Frozen features", 86.2, 0.794, "", ["clipb16_224"], "D13"),
    ("Frozen CLIP B/16 + MLP (3 seeds)", "Frozen features", 86.3, 0.806, "", ["clipb16_224"], "D13"),
    ("EffB0 + VLM-teacher KD (s1, s2)", "EffB0 KD", 5.3, 0.731, "", ["effb0_224"], "D14/D15"),
    ("EffB0 + CLIP-head KD (s0, s1)", "EffB0 KD", 5.3, 0.726, "", ["effb0_224"], "D21"),
    ("EffB0 + SigLIP2 feature KD (s1)", "EffB0 KD", 5.3, 0.751, "", ["effb0_224"], "D25"),
    ("EffB0 + two-teacher KD (3 seeds, headline)", "EffB0 KD", 5.3, 0.760, 0.013, ["effb0_224"], "D25"),
    ("FINAL: two-teacher KD + damaged-copy FT (s0)", "EffB0 KD", 5.3, 0.769, "", ["effb0_224"], "D31"),
    ("TinyCLIP-8M fine-tune (s1)", "Small CLIP", 8.0, 0.693, "", ["tinyclip8m_224"], "D25"),
    ("MobileCLIP2-S0 fine-tune (s1)", "Small CLIP", 11.4, 0.779, "", ["mc2s0_224"], "D25"),
    ("MobileCLIP2-S0 + two-teacher KD (s1)", "Small CLIP", 11.4, 0.783, "", ["mc2s0_224"], "D25 r3c"),
    ("Ensemble KD seeds 0+2", "Ensemble", 10.6, 0.775, "", ["effb0_224"] * 2, "results/ensemble"),
    ("Ensemble KD seeds 0+1+2", "Ensemble", 15.9, 0.772, "", ["effb0_224"] * 3, "results/ensemble"),
    ("Ensemble KD 3 seeds + SigLIP-KD", "Ensemble", 21.2, 0.782, "", ["effb0_224"] * 4, "results/ensemble"),
    ("Ensemble KD 3 seeds + MobileCLIP2", "Ensemble", 27.3, 0.786, "", ["effb0_224"] * 3 + ["mc2s0_224"], "results/ensemble"),
]


def time_backbones(n: int = 30) -> None:
    import torch
    from keepr.models import make_backbone
    torch.set_num_threads(4)
    rows = []
    for key, (name, px) in BACKBONES.items():
        try:
            bb, _ = make_backbone(name, pretrained=False)
        except Exception as e:  # e.g. TinyCLIP config needs network once
            print(f"skip {key}: {e}")
            continue
        bb.eval()
        x = torch.randn(1, 3, px, px)
        with torch.inference_mode():
            for _ in range(5):
                bb(x)
            ts = []
            for _ in range(n):
                t = time.perf_counter(); bb(x); ts.append((time.perf_counter() - t) * 1000)
        ts.sort()
        params = sum(p.numel() for p in bb.parameters()) / 1e6
        rows.append(dict(key=key, backbone=name, px=px, params_m=round(params, 2), ms_median=round(ts[n // 2], 1)))
        print(rows[-1])
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "latency.csv", index=False)
    import platform
    (OUT / "latency_machine.txt").write_text(f"{platform.processor()} | {platform.platform()} | torch {torch.__version__} | 4 threads\n")


def pareto_mask(cost, acc):
    """True where no other design is at least as cheap AND at least as accurate (and strictly better in one)."""
    keep = []
    for i, (c, a) in enumerate(zip(cost, acc)):
        dom = any((c2 <= c and a2 >= a) and (c2 < c or a2 > a) for j, (c2, a2) in enumerate(zip(cost, acc)) if j != i)
        keep.append(not dom)
    return keep


def plot() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.DataFrame(DESIGNS, columns=["design", "family", "params_m", "test_hi", "test_hi_std", "cost", "source"])
    lat_f = OUT / "latency.csv"
    lat = pd.read_csv(lat_f).set_index("key")["ms_median"].to_dict() if lat_f.exists() else {}
    df["cpu_ms"] = [sum(lat[k] for k in ks) if all(k in lat for k in ks) else float("nan") for ks in df.cost]
    df["pareto_params"] = pareto_mask(df.params_m, df.test_hi)
    axes = [("params_m", "Parameters (M, log scale)", "pareto_params")]
    if df.cpu_ms.notna().any():
        sub = df.cpu_ms.notna()
        df["pareto_latency"] = False
        df.loc[sub, "pareto_latency"] = pareto_mask(df.cpu_ms[sub], df.test_hi[sub])
        axes.append(("cpu_ms", "CPU latency (ms/photo, batch 1, log scale)", "pareto_latency"))
    OUT.mkdir(parents=True, exist_ok=True)
    df.drop(columns="cost").to_csv(OUT / "pareto_table.csv", index=False)

    colors = {"EffB0 fine-tune": "#7a7a7a", "EffB2 fine-tune": "#b07aa1", "Frozen features": "#59a14f",
              "EffB0 KD": "#4e79a7", "Small CLIP": "#f28e2b", "Ensemble": "#e15759"}
    fig, axs = plt.subplots(1, len(axes), figsize=(6.5 * len(axes), 5), squeeze=False)
    for ax, (x, xl, pm) in zip(axs[0], axes):
        d = df[df[x].notna()]
        for fam, g in d.groupby("family"):
            on, off = g[g[pm]], g[~g[pm]]
            ax.scatter(off[x], off.test_hi, s=30, facecolors="none", edgecolors=colors[fam], alpha=.7)
            ax.scatter(on[x], on.test_hi, s=55, color=colors[fam], edgecolors="black", linewidths=.6)
        front = d[d[pm]].sort_values(x)
        ax.step(front[x], front.test_hi, where="post", color="black", lw=1, ls="--", alpha=.6)
        for _, r in d[d[pm] | d.design.str.startswith("FINAL")].iterrows():
            ax.annotate(r.design.replace(" (3 seeds)", ""), (r[x], r.test_hi), fontsize=7,
                        xytext=(4, -10 if r.design.startswith("FINAL") else 4), textcoords="offset points")
        ax.axvline(10, color="red", lw=.8, ls=":") if x == "params_m" else None
        ax.set_xscale("log"); ax.set_xlabel(xl); ax.set_ylabel("Test pair accuracy, high-agreement")
        ax.grid(alpha=.25)
    axs[0][0].text(10.3, df.test_hi.min(), "<10M budget", color="red", fontsize=7)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in colors.items()]
    axs[0][0].legend(handles=handles, fontsize=7, loc="lower right", title="filled = Pareto-optimal, hollow = dominated", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "pareto.png", dpi=200)
    print(df[["design", "params_m", "cpu_ms", "test_hi"] + [a[2] for a in axes]].to_string())


if __name__ == "__main__":
    {"time": time_backbones, "plot": plot}[sys.argv[1] if len(sys.argv) > 1 else "plot"]()
