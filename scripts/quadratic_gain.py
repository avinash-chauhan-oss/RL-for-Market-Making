"""Proposition check: the attainable gain Delta V(theta) = V*(theta) - V(pi_0; theta) grows like theta^2,
where pi_0 is the optimal policy of the reference model. Exact values (dynamic programming and exact
policy evaluation, no Monte Carlo). Writes results/quadratic_gain.json and paper/figures/quadratic.pdf."""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmrl.dp import DPPolicy, evaluate_policy  # noqa: E402
from mmrl.presets import PRESETS  # noqa: E402

base = PRESETS["base"]
dp0 = DPPolicy(base)


def pi0(n, qs, ys):
    return np.repeat(dp0.bid[n][:, :1], len(ys), 1), np.repeat(dp0.ask[n][:, :1], len(ys), 1)


SETS = {
    "adverse": ("adverse_impact", 0.0, [0.025, 0.05, 0.1, 0.2, 0.4], "base"),
    "kappa_up": ("kappa", 1.5, [1.5 * (1 + x) for x in [0.025, 0.05, 0.1, 0.2, 0.4]], "base"),
    "kappa_down": ("kappa", 1.5, [1.5 * (1 - x) for x in [0.025, 0.05, 0.1, 0.2, 0.4]], "base"),
    "signal": ("signal_beta", 0.0, [0.625, 1.25, 2.5, 5.0, 10.0, 20.0], "signal"),
}
out = {}
for name, (key, ref, vals, preset) in SETS.items():
    rows = []
    for v in vals:
        cfg = dataclasses.replace(PRESETS[preset], **{key: v})
        if preset == "signal":
            cfg = dataclasses.replace(cfg, phi=base.phi, alpha=base.alpha)
        vstar = DPPolicy(cfg).value()
        v0 = evaluate_policy(cfg, pi0)
        rows.append(dict(value=v, theta=abs(v - ref), v_star=vstar, v_pi0=v0, dV=vstar - v0))
        print(name, v, rows[-1]["dV"], flush=True)
    th = np.array([r["theta"] for r in rows]); dv = np.array([r["dV"] for r in rows])
    slope = np.polyfit(np.log(th[:3]), np.log(dv[:3]), 1)[0]  # local log-log slope at small theta
    c_hat = 2 * dv[0] / th[0] ** 2  # curvature estimated from the smallest theta alone
    for r in rows:
        r["predicted_from_smallest"] = 0.5 * c_hat * r["theta"] ** 2
    out[name] = dict(key=key, reference=ref, rows=rows, small_theta_slope=float(slope), c_hat=float(c_hat))
    print(name, "slope", slope, flush=True)
(ROOT / "results" / "quadratic_gain.json").write_text(json.dumps(out, indent=1))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "savefig.bbox": "tight"})
lab = {"adverse": "Adverse impact $\\varepsilon$", "kappa_up": "Fill decay, $\\kappa'>\\kappa$", "kappa_down": "Fill decay, $\\kappa'<\\kappa$",
       "signal": "Signal strength $\\beta$"}
col = {"adverse": "#f47230", "kappa_up": "#00a37a", "kappa_down": "#7a5af5", "signal": "#257de0"}
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for name, d in out.items():
    th = np.array([r["theta"] for r in d["rows"]])
    th_rel = th / {"adverse": 0.1, "kappa_up": 0.5, "kappa_down": 0.5, "signal": 10.0}[name]  # main-grid sizes
    dv = np.array([r["dV"] for r in d["rows"]])
    ax.loglog(th_rel, dv, "o-", ms=3.5, lw=1, color=col[name], label=lab[name])
    ax.loglog(th_rel, [r["predicted_from_smallest"] for r in d["rows"]], ":", lw=0.9, color=col[name])
ax.set_xlabel("Misspecification size $\\theta/\\theta_{\\mathrm{main}}$")
ax.set_ylabel("Attainable gain $\\Delta V$")
ax.legend(fontsize=7, loc="upper left")
fig.savefig(ROOT / "paper" / "figures" / "quadratic.pdf"); fig.savefig(ROOT / "paper" / "figures" / "quadratic.png", dpi=200)
print("ok")
