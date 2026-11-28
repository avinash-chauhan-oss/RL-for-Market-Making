"""From results/replay/daily.json: paper/tables/replay_risk.tex and paper/figures/replay_depth_curve.pdf."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from figures import C, FIG
d = json.loads((ROOT / "results" / "replay" / "daily.json").read_text())
f = lambda x: f"{x:.1f}" if x >= 0 else f"$-${-x:.1f}"
L = ["\\begin{tabular}{llrrrrr}", "\\toprule",
     "Rebate & Policy & Objective & Day-clustered CI & Profitable days & PnL sd & Mean $|q|$ \\\\", "\\midrule"]
for rb, rows in d["risk"].items():
    for k, r in rows.items():
        L.append(f"{rb} bp & {k} & {f(100*r['objective'])} & $\\pm$ {100*r['day_ci95']:.1f} & {r['days_profitable']}/{r['n_days']} & {100*r['pnl_sd']:.0f} & {r['mean_abs_q']:.2f} \\\\")
    L.append("\\midrule")
L = L[:-1] + ["\\bottomrule", "\\end{tabular}"]
(ROOT / "paper" / "tables" / "replay_risk.tex").write_text("\n".join(L) + "\n")
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.2), sharex=True)
for ax, (rb, c) in zip(axes, d["curve"].items()):
    x = 100 * np.array(c["depth"])
    ax.plot(x, 100 * np.array(c["train"]), "o-", ms=3, lw=1.2, color=C["PPO"], label="Training days")
    ax.plot(x, 100 * np.array(c["test"]), "s--", ms=3, lw=1.2, color=C["SAC"], label="Held-out days")
    ax.axhline(0, color=C["CJ"], lw=0.8); ax.set_title(f"Rebate {rb} bp", fontsize=9); ax.set_xlabel("Fixed depth (USD per BTC)")
axes[0].set_ylabel("Objective (cents / episode)"); axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "replay_depth_curve.pdf"); fig.savefig(FIG / "replay_depth_curve.png", dpi=200)
