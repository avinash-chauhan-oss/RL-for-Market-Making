"""Fill clustering with and without conditioning on volatility (training days).

For a bid at depth d, f_t = 1 if a seller-initiated trade prints strictly below the bid in bar t+1.
Unconditional ratio:  P(f_{t+l} = 1 | f_t = 1) / P(f = 1).
Volatility-conditioned ratio: P(f_{t+l} = 1 | f_t = 1) / E[p_v(t+l) | f_t = 1], where p_v(s) is the
unconditional fill probability in the volatility decile of bar s, and volatility is the realised
absolute mid change over the 60 seconds ending at bar s. A ratio near 1 means that the clustering is
explained by volatility clustering; a ratio above 1 is excess clustering beyond volatility.
Writes results/replay/cluster.json and paper/figures/replay_cluster.pdf.
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from figures import C, FIG
from mmrl.replay import load_days
from train_replay import TRAIN

d = load_days(TRAIN, "bars_100ms"); mid = d["mid"]; day = d["day_id"]
same_next = np.roll(day, -1) == day
# trailing 60-s realised absolute mid change, computed within each day
absd = np.abs(np.diff(mid, prepend=mid[0])); absd[np.r_[True, day[1:] != day[:-1]]] = 0.0
cs = np.cumsum(absd); W = 600
vol = cs - np.r_[np.zeros(W), cs[:-W]]
dec = np.searchsorted(np.quantile(vol, np.linspace(0, 1, 11)[1:-1]), vol)  # deciles 0..9
lags = np.unique(np.round(np.logspace(0, 3.5, 25)).astype(int))
out = {"lags_s": (lags / 10).tolist(), "depths_usd": {}}
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
for dep, col in [(0.05, C["PPO"]), (0.1, C["SAC"]), (0.2, C["model"])]:
    bp = np.floor((mid - dep) / 0.001 + 1e-9) * 0.001
    f = (np.roll(d["min_sell"], -1) < bp - 1e-9) & same_next
    p = f.mean()
    pv = np.array([f[dec == k].mean() for k in range(10)])[dec]
    unc, cond = [], []
    for l in lags:
        a, b = f[:-l], f[l:]
        ok = a & (day[l:] == day[:-l])
        unc.append(b[ok].mean() / p)
        cond.append(b[ok].mean() / pv[l:][ok].mean())
    lab = f"$\\delta$ = \\${100*dep:.0f}"
    axes[0].loglog(lags / 10, unc, "-", color=col, lw=1.2, label=lab)
    axes[1].loglog(lags / 10, cond, "-", color=col, lw=1.2, label=lab)
    out["depths_usd"][f"{100*dep:.0f}"] = {"p_fill": float(p), "p_by_vol_decile": [float(x) for x in np.unique(pv)],
                                          "unconditional": [float(x) for x in unc], "vol_conditioned": [float(x) for x in cond]}
for ax, t in zip(axes, ["(a) Unconditional", "(b) Relative to the volatility decile"]):
    ax.axhline(1, color=C["CJ"], lw=0.8); ax.set_title(t, fontsize=9); ax.set_xlabel("Seconds since a bid fill")
axes[0].set_ylabel("Fill probability ratio"); axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "replay_cluster.pdf"); fig.savefig(FIG / "replay_cluster.png", dpi=200)
(ROOT / "results" / "replay" / "cluster.json").write_text(json.dumps(out, indent=1))
for k, v in out["depths_usd"].items():
    i1, i10, i60 = [int(np.argmin(np.abs(np.array(out["lags_s"]) - s))) for s in (1, 10, 60)]
    print(f"depth ${k}: p={v['p_fill']:.4f} vol-decile p range {min(v['p_by_vol_decile']):.5f}-{max(v['p_by_vol_decile']):.5f}; "
          f"ratio at 1/10/60 s: unc {v['unconditional'][i1]:.1f}/{v['unconditional'][i10]:.1f}/{v['unconditional'][i60]:.1f}, "
          f"vol-cond {v['vol_conditioned'][i1]:.1f}/{v['vol_conditioned'][i10]:.1f}/{v['vol_conditioned'][i60]:.1f}")
