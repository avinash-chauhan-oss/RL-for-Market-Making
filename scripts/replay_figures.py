"""Real-data diagnostics figure: fill curve vs calibrated exponential, and fill clustering."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from figures import C, FIG
from mmrl.replay import load_days
from train_replay import TRAIN

d = load_days(TRAIN, "bars_100ms"); mid = d["mid"]; same = np.roll(d["day_id"], -1) == d["day_id"]
cal = json.loads((ROOT / "results" / "replay" / "calibration.json").read_text())
fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.5))
fc = cal["fill_curve"]; dl = np.array(fc["delta"])
a.semilogy(100 * dl, 0.5 * (np.array(fc["p_bid"]) + np.array(fc["p_ask"])), "o", ms=3.5, color=C["PPO"], label="Measured (training days)")
a.semilogy(100 * dl, cal["lambda"] * np.exp(-cal["kappa"] * dl), color=C["CJ"], lw=1, label=f"Fit $\\lambda e^{{-\\kappa\\delta}}$, $\\kappa$={cal['kappa']/100:.3f} per USD")
a.set_xlabel("Quote depth $\\delta$ (USD per BTC)"); a.set_ylabel("Fill probability per 100 ms"); a.legend(fontsize=7)
from matplotlib.ticker import NullFormatter
a.yaxis.set_minor_formatter(NullFormatter()); a.set_title("(a) Fill curve", fontsize=9)
lags = np.unique(np.round(np.logspace(0, 3.5, 25)).astype(int))
for dep, col in [(0.05, C["PPO"]), (0.1, C["SAC"]), (0.2, C["model"])]:
    bp = np.floor((mid - dep) / 0.001 + 1e-9) * 0.001
    f = (np.roll(d["min_sell"], -1) < bp - 1e-9) & same
    p = f.mean()
    a2 = [f[l:][f[:-l]].mean() / p for l in lags]
    b.loglog(lags / 10, a2, "-", color=col, lw=1.2, label=f"$\\delta$ = \\${100*dep:.0f}")
b.axhline(1, color=C["CJ"], lw=0.8); b.text(0.12, 1.15, "independent fills", fontsize=7)
b.set_xlabel("Seconds since a bid fill"); b.set_ylabel("P(fill | earlier fill) / P(fill)"); b.legend(fontsize=7); b.set_title("(b) Fill clustering", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "replay_diagnostics.pdf"); fig.savefig(FIG / "replay_diagnostics.png", dpi=200)
