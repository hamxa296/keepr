"""Report version of the final model's reliability diagram, from results/stress/reliability_bins.csv (D39)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

b = pd.read_csv("results/stress/reliability_bins.csv").dropna()
m = json.load(open("results/stress/stress_metrics.json"))
fig, ax = plt.subplots(figsize=(3.4, 3.0), dpi=200)
w = b.hi - b.lo
ax.bar(b.lo, b.accuracy, width=w, align="edge", color="#4878a8", edgecolor="white", label="accuracy per bin")
ax.plot([0.5, 1], [0.5, 1], "--", color="#444", lw=1, label="perfect calibration")
ax.set_xlim(0.5, 1); ax.set_ylim(0, 1.02)
ax.set_xlabel("confidence max(p, 1-p)"); ax.set_ylabel("accuracy")
ax.set_title(f"Final model, test pairs (T={m['temperature']:.2f}, ECE={m['clean']['ece']:.3f})", fontsize=8)
ax.legend(fontsize=7, loc="upper left"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("report/figures/reliability_final.png")
