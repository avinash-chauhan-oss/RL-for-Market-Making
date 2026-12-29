"""Figures for the journal revision: risk frontier (signal setting) and the screening plot.
Reads results/model_based.json and results/screen.json; writes paper/figures/{risk_frontier,screen}.pdf."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "legend.frameon": False,
    "savefig.bbox": "tight",
})
C = {"CJ": "#222222", "DP optimum": "#7a5af5", "CJ alpha (first order)": "#00a37a", "PPO": "#257de0",
     "CJ + signal skew": "#d9534f"}
LBL = {"CJ": "CJ (ignores signal)", "DP optimum": "Exact optimum (DP)", "CJ alpha (first order)": "First-order alpha solution",
       "PPO": "PPO (5–10 seeds)", "CJ + signal skew": "CJ + signal skew"}

mb = json.loads((ROOT / "results" / "model_based.json").read_text())
risk = mb["risk"]
phis = sorted(risk, key=float)
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for pol, mk in [("CJ", "s"), ("CJ alpha (first order)", "D"), ("DP optimum", "o"), ("PPO", "^")]:
    pts = [(risk[p][pol]["pnl_sd"], risk[p][pol]["pnl"], float(p)) for p in phis if pol in risk[p]]
    x, y, ph = zip(*pts)
    ax.plot(x, y, marker=mk, ms=4, lw=1, color=C[pol], label=LBL[pol], ls="-" if pol != "PPO" else "none")
    if pol == "DP optimum":
        for xi, yi, p in pts:
            ax.annotate(f"$\\phi={p:g}$", (xi, yi), textcoords="offset points", xytext=(-30, 3), fontsize=7, color="#555")
sk = risk["0.5"]["CJ + signal skew"]
ax.plot(sk["pnl_sd"], sk["pnl"], marker="x", color=C["CJ + signal skew"], ls="none", label="CJ + signal skew ($\\phi=0.5$)")
ax.set_xlabel("Standard deviation of terminal PnL")
ax.set_ylabel("Mean terminal PnL")
ax.legend(fontsize=7, loc="lower right")
fig.savefig(FIG / "risk_frontier.pdf")
fig.savefig(FIG / "risk_frontier.png", dpi=200)

sc = json.loads((ROOT / "results" / "screen.json").read_text())
fig, ax = plt.subplots(figsize=(4.6, 3.2))
mk = {"base": "o", "jumps": "o", "adverse": "v", "kappa_mis": "s", "signal": "D"}
name = {"base": "Reference / jumps", "adverse": "Adverse selection", "kappa_mis": "Fill decay", "signal": "Alpha signal"}
seen = set()
for r in sc:
    key = "base" if r["preset"] in ("base", "jumps") else r["preset"]
    lab = name[key] if key not in seen else None
    seen.add(key)
    ax.errorbar(r["gap_pct"], r["gain_pct"], yerr=100 * (r["ppo_ci"] or 0) / r["v_cj"], fmt=mk[r["preset"]], ms=4,
                color={"base": "#222", "adverse": "#f47230", "kappa_mis": "#00a37a", "signal": "#257de0"}[key], label=lab, lw=0.8)
g = np.logspace(-2, 3.2, 50)
ax.plot(g, g, color="#999", lw=0.8, ls="--", label="PPO gain = attainable gain")
ax.axhline(0, color="#999", lw=0.6)
ax.set_xscale("log")
ax.set_yscale("symlog", linthresh=1.0)
ax.set_ylim(-3, 2000)
ax.set_xlabel("Attainable gain $\\Delta V$ over CJ (% of CJ, from DP)")
ax.set_ylabel("PPO gain over CJ (% of CJ)")
ax.legend(fontsize=7, loc="upper left")
fig.savefig(FIG / "screen.pdf")
fig.savefig(FIG / "screen.png", dpi=200)
print("ok")
