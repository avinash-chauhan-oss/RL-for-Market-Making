"""Controlled grid at parameters calibrated to BTCUSDT (presets btc_*): baselines, exact optimum and PPO.
Writes results/btc_table.json and paper/tables/btc.tex. Objective in US dollars per one-minute episode
(0.01 BTC lots)."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmrl.baselines import AlphaCJPolicy, CarteaJaimungalPolicy, ImpactCJPolicy  # noqa: E402
from mmrl.dp import DPPolicy  # noqa: E402
from mmrl.evaluate import rollout, summarise  # noqa: E402
from mmrl.presets import BTC_ASSUMED, PRESETS  # noqa: E402

N, SEED = 20_000, 10_000
SETS = ["btc_base", "btc_latency", "btc_kappa_mis", "btc_adverse", "btc_signal"]
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
out = {}
for name in SETS:
    cfg = PRESETS[name]
    pols = {"CJ (closed form)": CarteaJaimungalPolicy(cfg, **BTC_ASSUMED)}
    if name == "btc_signal":
        pols["Model-based correction"] = AlphaCJPolicy(cfg, **BTC_ASSUMED)
    if name == "btc_adverse":
        pols["Model-based correction"] = ImpactCJPolicy(cfg, **BTC_ASSUMED)
    if name == "btc_kappa_mis":
        pols["CJ with true kappa (oracle)"] = CarteaJaimungalPolicy(cfg)
    if cfg.latency == 0:
        pols["DP optimum (oracle)"] = DPPolicy(cfg, db_step=0.001)
    rows = {}
    for k, p in pols.items():
        s = summarise(rollout(p, cfg, N, SEED))
        rows[k] = dict(objective=s["objective"], ci95=1.96 * s["objective_se"], pnl=s["pnl"], pnl_std=s["pnl_std"],
                       mean_abs_q=s["mean_abs_q"], fills=s["fills_bid"] + s["fills_ask"], n_seeds=None)
    files = [f for f in sorted(glob.glob(str(ROOT / "results" / "runs" / f"ppo_{name}_s?{TAG}.json")))]
    if files:
        ev = [json.load(open(f))["eval"] for f in files]
        obj = np.array([e["objective"] for e in ev])
        h = stats.t.ppf(0.975, len(obj) - 1) * obj.std(ddof=1) / np.sqrt(len(obj)) if len(obj) > 1 else float("nan")
        rows["PPO"] = dict(objective=float(obj.mean()), ci95=float(h), pnl=float(np.mean([e["pnl"] for e in ev])),
                           pnl_std=float(np.mean([e["pnl_std"] for e in ev])), mean_abs_q=float(np.mean([e["mean_abs_q"] for e in ev])),
                           fills=float(np.mean([e["fills_bid"] + e["fills_ask"] for e in ev])), n_seeds=len(obj))
    cj = rows["CJ (closed form)"]["objective"]
    for r in rows.values():
        r["vs_cj_pct"] = 100 * (r["objective"] - cj) / cj
    out[name] = rows
    print(name, {k: round(v["objective"], 4) for k, v in rows.items()}, flush=True)
(ROOT / "results" / "btc_table.json").write_text(json.dumps(out, indent=1))

head = {"btc_base": "None", "btc_latency": "Latency", "btc_kappa_mis": "Fill decay", "btc_adverse": "Adverse sel.", "btc_signal": "Signal"}
spec = [("Closed-form CJ", "CJ (closed form)"), ("Model-based correction", "Model-based correction"),
        ("CJ with true $\\kappa'$ (oracle)", "CJ with true kappa (oracle)"), ("PPO", "PPO"), ("Exact optimum (DP oracle)", "DP optimum (oracle)")]
L = ["\\begin{tabular}{l" + "r" * len(SETS) + "}", "\\toprule", "Misspecification & " + " & ".join(head[s] for s in SETS) + " \\\\", "\\midrule"]
for lab, key in spec:
    cells = []
    for s in SETS:
        r = out[s].get(key)
        if r is None:
            cells.append("--")
        else:
            pct = r["vs_cj_pct"]
            sign = "+" if pct >= 0 else "$-$"
            cells.append(f"{r['objective']:.3f} \\scriptsize{{({sign}{abs(pct):.1f}\\%)}}")
    if all(c == "--" for c in cells):
        continue
    if key == "PPO" and "PPO" in out[SETS[0]]:
        lab = f"PPO ({out[SETS[0]]['PPO']['n_seeds']} seeds)"
    L.append(lab + " & " + " & ".join(cells) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
(ROOT / "paper" / "tables" / "btc.tex").write_text("\n".join(L) + "\n")
print("ok")
