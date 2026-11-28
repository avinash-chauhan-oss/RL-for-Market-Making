"""Appendix figure: PPO and SAC learning curves (results/curves) against CJ and the DP optimum."""
import glob, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from figures import C, FIG
tab = json.loads((ROOT / "results" / "main_table.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4))
for ax, pr, title in zip(axes, ["base", "signal"], ["No misspecification", "Alpha signal"]):
    for algo, col in [("ppo", C["PPO"]), ("sac", C["SAC"])]:
        for i, f in enumerate(sorted(glob.glob(str(ROOT / "results" / "curves" / f"{algo}_{pr}_s*.json")))):
            c = np.array(json.load(open(f))["curve"]); c = c[c[:, 0] > 0]
            ax.plot(c[:, 0], c[:, 1], color=col, lw=1.1, alpha=0.85, label=algo.upper() if i == 0 else None)
    ax.axhline(tab[pr]["CJ (closed form)"]["objective"], color=C["CJ"], lw=0.8, label="Closed-form CJ")
    ax.axhline(tab[pr]["DP optimum (oracle)"]["objective"], color=C["CJ"], lw=0.8, ls="--", label="DP optimum")
    ax.axvline(3e5, color="#8a8a8a", lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_xlim(5e4, 6e6); ax.set_title(title, fontsize=9); ax.set_xlabel("Environment steps")
    lo = tab[pr]["CJ (closed form)"]["objective"]; ax.set_ylim(0.6 * lo, 1.08 * tab[pr]["DP optimum (oracle)"]["objective"])
axes[0].set_ylabel("Objective (2,000 eval. episodes)"); axes[0].legend(fontsize=7, loc="lower right", framealpha=0.9, frameon=True)
fig.tight_layout(); fig.savefig(FIG / "learning_curves.pdf"); fig.savefig(FIG / "learning_curves.png", dpi=200)
