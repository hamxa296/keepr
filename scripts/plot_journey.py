"""Report figure: test high-agreement accuracy at each milestone of the project, in the order we tried
them. Numbers copied from docs/decisions.md (entry in brackets); selection was always on val."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

steps = [  # label, test hi, sd (or None), decision entry, kind
    ("Baseline\nEffB0 (29 Nov)", 0.714, 0.019, "D27", "base"),
    ("Qwen2.5-VL\nlogit KD (4 Dec)", 0.714, 0.031, "D14", "fail"),
    ("Recipe ablations\nbest 3-seed (5 Dec)", 0.717, 0.003, "D23", "fail"),
    ("CLIP-head\nlogit KD (5 Dec)", 0.726, 0.002, "D21", "fail"),
    ("SigLIP2\nfeature KD (5 Dec)", 0.748, None, "D25", "win"),
    ("CLIP-L+SigLIP2\nfeature KD (5 Dec)", 0.760, 0.013, "D25", "win"),
    ("+ damaged-copy\nFT, final (10 Dec)", 0.769, None, "D31", "win"),
]
col = {"base": "#777777", "fail": "#c0504d", "win": "#2e75b6"}
fig, ax = plt.subplots(figsize=(7.0, 2.6), dpi=200)
xs = range(len(steps))
for x, (lab, y, sd, d, k) in zip(xs, steps):
    ax.errorbar(x, y, yerr=sd or 0, fmt="o", color=col[k], capsize=3, ms=6)
    ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(7, -3), ha="left", fontsize=7)
ax.plot(xs, [s[1] for s in steps], "-", color="#bbbbbb", zorder=0)
ax.axhline(0.806, ls="--", color="#548235", lw=1); ax.text(-0.4, 0.809, "frozen CLIP-B/16 head, 86M (0.806)", fontsize=7, color="#548235")
ax.axhline(0.827, ls=":", color="#548235", lw=1); ax.text(-0.4, 0.830, "frozen two-teacher bound, ~730M (0.827)", fontsize=7, color="#548235")
ax.set_xticks(list(xs)); ax.set_xticklabels([s[0] for s in steps], fontsize=6.5)
ax.set_ylabel("test high-agreement acc.", fontsize=8); ax.set_ylim(0.68, 0.845); ax.tick_params(axis="y", labelsize=7)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig("report/figures/journey.png")
