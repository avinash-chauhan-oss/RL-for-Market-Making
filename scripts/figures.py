"""Paper figures. Reads results/main_table.json and trained models; writes paper/figures/*.pdf."""
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stable_baselines3 import PPO  # noqa: E402

from mmrl.env import MarketMakingVecEnv  # noqa: E402
from mmrl.presets import PRESETS, BASELINE_ASSUMED  # noqa: E402
from mmrl.baselines import CarteaJaimungalPolicy  # noqa: E402
from mmrl.evaluate import rollout, summarise  # noqa: E402

FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
C = {"PPO": "#257de0", "SAC": "#f47230", "SAC1M": "#b5470f", "model": "#00b894", "AS": "#8a8a8a", "CJ": "#222222", "mb": "#7a5af5"}
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5, "legend.frameon": False, "savefig.bbox": "tight",
})
LABEL = {"base": "No misspecification", "signal": "Alpha signal", "adverse": "Adverse selection",
         "latency": "Latency (3 steps)", "kappa_mis": "Mis-calibrated fills", "jumps": "Jumps (control)"}


def main_figure():
    table = json.loads((ROOT / "results" / "main_table.json").read_text())
    order = ["base", "jumps", "latency", "kappa_mis", "adverse", "signal"]
    order = [o for o in order if o in table]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    series = [("A-S (tuned)", "AS", "s"), ("Naive CJ correction", "model", "D"), ("Model-based correction", "mb", "P"), ("PPO", "PPO", "o"), ("SAC ($3\\times10^5$ steps)", "SAC", "^"), ("SAC ($10^6$ steps)", "SAC1M", "v"),
              ("Exact optimum (DP oracle)", "DP", "o")]
    offsets = [-0.36, -0.24, -0.12, 0.0, 0.12, 0.24, 0.0]  # the oracle sits on the PPO row as an open ring
    for (lab, key, mk), off in zip(series, offsets):
        xs, ys, es = [], [], []
        for i, name in enumerate(order):
            rows = table[name]
            if key == "AS":
                r = next(v for k, v in rows.items() if k.startswith("A-S"))
            elif key == "DP":
                if "DP optimum (oracle)" not in rows:
                    continue
                r = rows["DP optimum (oracle)"]
            elif key == "model":
                cands = [k for k in rows if k.startswith("CJ +")]
                if not cands:
                    continue
                r = rows[cands[0]]
            elif key == "mb":
                cands = [k for k in rows if k.startswith("Model-based")]
                if not cands:
                    continue
                r = rows[cands[0]]
            elif key == "SAC1M":
                if "SAC (1M steps)" not in rows:
                    continue
                r = rows["SAC (1M steps)"]
            else:
                if key not in rows:
                    continue
                r = rows[key]
            ref = rows["CJ (closed form)"]["objective"]
            xs.append(r["vs_cj_pct"]); ys.append(i + off); es.append(100 * r["ci95"] / ref)
        if xs and key == "DP":
            ax.plot(xs, ys, "o", ms=8, mfc="none", mec=C["CJ"], mew=1.2, label=lab)
        elif xs:
            ax.errorbar(xs, ys, xerr=es, fmt=mk, ms=5, color=C[key], ecolor=C[key], elinewidth=1, capsize=0, label=lab)
    ax.axvline(0, color=C["CJ"], lw=0.8)
    ax.text(1.0, len(order) - 0.5, "closed-form CJ", fontsize=7.5, color=C["CJ"], va="bottom", ha="left")
    ax.set_yticks(range(len(order)), [LABEL[o] for o in order])
    ax.set_ylim(-0.6, len(order) - 0.2)
    ax.set_xlabel("Objective relative to closed-form CJ (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=7.5)
    fig.savefig(FIG / "main_results.pdf")
    fig.savefig(FIG / "main_results.png", dpi=200)


def load_ppo(preset, seed=0):
    return PPO.load(ROOT / "results" / "runs" / f"ppo_{preset}_s{seed}.zip", device="cpu")


def policy_depths(model, cfg, q, step, y=0.0):
    env = MarketMakingVecEnv(cfg, num_envs=len(q), seed=0)
    env.reset()
    env.q = np.asarray(q, float)
    env.step_idx = step
    env.X = np.full(len(q), y)
    a, _ = model.predict(env._obs(), deterministic=True)
    return env.action_to_depth(a)


def policy_figure():
    """Learned vs optimal quotes as a function of inventory, mid-episode, no misspecification."""
    cfg = PRESETS["base"]
    q = np.arange(-8, 9)
    step = cfg.n_steps // 2
    cj = CarteaJaimungalPolicy(cfg).depths_at(q.astype(float), step)
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.4), sharey=True)
    for j, (ax, side) in enumerate(zip(axes, ["Bid depth", "Ask depth"])):
        ax.plot(q, cj[:, j], color=C["CJ"], lw=2, label="CJ optimum")
        for s in range(3):
            d = policy_depths(load_ppo("base", s), cfg, q, step)
            ax.plot(q, d[:, j], color=C["PPO"], lw=1.2, alpha=0.8, label="PPO (3 seeds)" if s == 0 else None)
        ax.set_title(side, fontsize=9)
        ax.set_xlabel("Inventory $q$")
    axes[0].set_ylabel("Depth from mid, $t=T/2$")
    axes[0].legend(fontsize=7.5)
    fig.savefig(FIG / "policy_base.pdf")
    fig.savefig(FIG / "policy_base.png", dpi=200)


def signal_figure():
    """Quote skew as a function of the signal for q = 0."""
    cfg = PRESETS["signal"]
    sd = cfg.signal_eta / np.sqrt(2 * cfg.signal_theta)
    ys = np.linspace(-2.5, 2.5, 41) * sd
    step = cfg.n_steps // 2
    tau = cfg.terminal_time - step * cfg.dt
    from mmrl.dp import DPPolicy
    raw = cfg.signal_beta * ys * (1 - np.exp(-cfg.signal_theta * tau)) / cfg.signal_theta
    d0 = CarteaJaimungalPolicy(cfg, **BASELINE_ASSUMED).depths_at(np.zeros(1), step)[0]
    bid = np.clip(d0[0] - raw, 0, cfg.max_depth); ask = np.clip(d0[1] + raw, 0, cfg.max_depth)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.plot(ys / sd, 0.5 * (ask - bid), color=C["model"], lw=2, label="CJ + signal skew")
    dp = DPPolicy(cfg)
    j = cfg.max_inventory
    dpb = np.interp(ys, dp.ys, dp.bid[step, j]); dpa = np.interp(ys, dp.ys, dp.ask[step, j])
    ax.plot(ys / sd, 0.5 * (dpa - dpb), color=C["CJ"], lw=1.2, ls="--", label="Exact optimum (DP)")
    for s in range(3):
        m = load_ppo("signal", s)
        d = np.array([policy_depths(m, cfg, [0.0], step, y)[0] for y in ys])
        ax.plot(ys / sd, 0.5 * (d[:, 1] - d[:, 0]), color=C["PPO"], lw=1.2, alpha=0.8, label="PPO (3 seeds)" if s == 0 else None)
    ax.axhline(0, color="#8a8a8a", lw=0.8, label="CJ (ignores signal)")
    ax.set_xlabel("Signal $Y_t$ (standard deviations)")
    ax.set_ylabel("Quote skew $(\\delta^a-\\delta^b)/2$")
    ax.legend(fontsize=7)
    fig.savefig(FIG / "policy_signal.pdf")
    fig.savefig(FIG / "policy_signal.png", dpi=200)


def sweep_figure():
    files = glob.glob(str(ROOT / "results" / "runs" / "ppo_*_sw_*.json"))
    if not files:
        return
    groups = {}
    for f in files:
        d = json.load(open(f))
        m = re.search(r"ppo_(\w+?)_s(\d+)_sw_([a-z_]+?)([\d.]+)\.json$", Path(f).name)
        preset, key, val = m.group(1), m.group(3), float(m.group(4))
        groups.setdefault((preset, key), {}).setdefault(val, []).append(d["eval"]["objective"])
    # add the main-grid point (10 seeds) for each preset
    main = {"adverse": ("adverse_impact", 0.1), "latency": ("latency", 3), "signal": ("signal_beta", 10.0), "kappa_mis": ("kappa", 1.0)}
    for preset, (key, val) in main.items():
        objs = [json.load(open(f))["eval"]["objective"] for f in glob.glob(str(ROOT / "results" / "runs" / f"ppo_{preset}_s[0-9].json"))]
        if (preset, key) in groups and objs:
            groups[(preset, key)][val] = objs
    # the reference model is the zero point of each sweep (kappa' = 1.5 for the fill-decay sweep)
    base_objs = [json.load(open(f))["eval"]["objective"] for f in glob.glob(str(ROOT / "results" / "runs" / "ppo_base_s[0-9].json"))]
    if ("kappa_mis", "kappa") in groups and base_objs:
        groups[("kappa_mis", "kappa")][1.5] = base_objs
    from mmrl.dp import DPPolicy
    titles = {"adverse_impact": "Adverse impact $\\varepsilon$", "latency": "Latency $\\ell$ (steps)",
              "signal_beta": "Signal strength $\\beta$", "kappa": "True fill decay $\\kappa'$"}
    keys = [k for k in [("adverse", "adverse_impact"), ("latency", "latency"), ("signal", "signal_beta"), ("kappa_mis", "kappa")] if k in groups]
    fig, axes = plt.subplots(1, len(keys), figsize=(7.0, 2.3))
    import dataclasses
    for ax, (preset, key) in zip(np.atleast_1d(axes), keys):
        vals = sorted(groups[(preset, key)])
        gains, errs, dps = [], [], []
        for v in vals:
            cfg = dataclasses.replace(PRESETS[preset], **{key: type(getattr(PRESETS[preset], key))(v)})
            cj = summarise(rollout(CarteaJaimungalPolicy(cfg, **BASELINE_ASSUMED), cfg, 20_000, 10_000))["objective"]
            o = np.array(groups[(preset, key)][v])
            gains.append(100 * (o.mean() / cj - 1))
            dps.append(100 * (summarise(rollout(DPPolicy(cfg), cfg, 20_000, 10_000))["objective"] / cj - 1) if cfg.latency == 0 else np.nan)
            errs.append(100 * (1.96 * o.std(ddof=1) / np.sqrt(len(o)) if len(o) > 1 else 0) / abs(cj))
        if not np.all(np.isnan(dps)):
            ax.plot(vals, dps, "o--", mfc="none", color=C["CJ"], ms=5, lw=0.8, label="Exact optimum (DP)")
        ax.errorbar(vals, gains, yerr=errs, fmt="o-", color=C["PPO"], ms=4, lw=1.2, elinewidth=1, capsize=0, label="PPO")
        ax.axhline(0, color=C["CJ"], lw=0.8)
        ax.set_xlabel(titles[key])
        if key == "latency":
            ax.set_xticks(vals)
    for ax in np.atleast_1d(axes):
        ax.set_ylabel("Objective vs CJ (%)", fontsize=8)
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG / "sweeps.pdf")
    fig.savefig(FIG / "sweeps.png", dpi=200)


if __name__ == "__main__":
    which = sys.argv[1:] or ["main", "policy", "signal", "sweep"]
    if "main" in which:
        main_figure()
    if "policy" in which:
        policy_figure()
    if "signal" in which:
        signal_figure()
    if "sweep" in which:
        sweep_figure()
