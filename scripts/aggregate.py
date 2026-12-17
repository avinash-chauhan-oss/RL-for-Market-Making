"""Aggregate RL runs and baselines into the main results table (results/main_table.{json,md})."""
import json
import sys
from pathlib import Path

import numpy as np


def fmt_pct(x):
    s = f"{x:+.1f}"
    return "$-$" + s[1:] if s.startswith("-") else s

from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmrl.presets import PRESETS, BASELINE_ASSUMED  # noqa: E402
from mmrl.baselines import (  # noqa: E402
    CarteaJaimungalPolicy, AvellanedaStoikovPolicy, FixedSpreadPolicy, SignalSkewCJPolicy, ImpactAwareCJPolicy,
    AlphaCJPolicy, ImpactCJPolicy,
)
from mmrl.evaluate import rollout, summarise  # noqa: E402
from mmrl.dp import DPPolicy  # noqa: E402

EVAL_SEED, N = 10_000, 20_000  # identical to scripts/train.py
AS_GAMMAS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]


def baselines_for(name, cfg):
    out = {}
    out["CJ (closed form)"] = CarteaJaimungalPolicy(cfg, **BASELINE_ASSUMED)
    best = max(AS_GAMMAS, key=lambda g: summarise(rollout(AvellanedaStoikovPolicy(cfg, g, kappa=1.5), cfg, 5000, 1))["objective"])
    out[f"A-S (tuned, gamma={best})"] = AvellanedaStoikovPolicy(cfg, best, kappa=1.5)
    out["Fixed depth 1/kappa"] = FixedSpreadPolicy(cfg, 1 / 1.5)
    if name == "kappa_mis":
        out["CJ oracle (true kappa)"] = CarteaJaimungalPolicy(cfg)
    if cfg.latency == 0:
        out["DP optimum (oracle)"] = DPPolicy(cfg)
    if name == "signal":
        out["CJ + signal skew"] = SignalSkewCJPolicy(cfg, **BASELINE_ASSUMED)
        out["Model-based: CJ alpha (first order)"] = AlphaCJPolicy(cfg, **BASELINE_ASSUMED)
    if name == "adverse":
        out["CJ + impact widening"] = ImpactAwareCJPolicy(cfg, **BASELINE_ASSUMED)
        out["Model-based: impact-aware CJ"] = ImpactCJPolicy(cfg, **BASELINE_ASSUMED)
    return out


def main():
    table = {}
    for name, cfg in PRESETS.items():
        if name in ("latency_obs", "randomized"):
            continue
        rows = {}
        for bname, pol in baselines_for(name, cfg).items():
            r = summarise(rollout(pol, cfg, N, EVAL_SEED))
            rows[bname] = {"objective": r["objective"], "ci95": 1.96 * r["objective_se"], "pnl": r["pnl"],
                           "pnl_std": r["pnl_std"], "mean_abs_q": r["mean_abs_q"], "n_seeds": None}
        for algo in ["ppo", "sac"]:
            files = sorted((ROOT / "results" / "runs").glob(f"{algo}_{name}_s[0-9]*.json"))
            files = [f for f in files if f.stem.split("_s")[-1].isdigit()]
            if not files:
                continue
            ev = [json.loads(f.read_text())["eval"] for f in files]
            obj = np.array([e["objective"] for e in ev])
            n = len(obj)
            half = stats.t.ppf(0.975, n - 1) * obj.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
            rows[algo.upper()] = {
                "objective": float(obj.mean()), "ci95": float(half), "pnl": float(np.mean([e["pnl"] for e in ev])),
                "pnl_std": float(np.mean([e["pnl_std"] for e in ev])),
                "mean_abs_q": float(np.mean([e["mean_abs_q"] for e in ev])), "n_seeds": n,
                "best_seed": float(obj.max()), "worst_seed": float(obj.min()),
            }
        files = sorted((ROOT / "results" / "runs").glob(f"sac_{name}_s[0-9]_1m.json"))
        if files:
            ev = [json.loads(f.read_text())["eval"] for f in files]
            obj = np.array([e["objective"] for e in ev]); n = len(obj)
            rows["SAC (1M steps)"] = {
                "objective": float(obj.mean()), "ci95": float(stats.t.ppf(0.975, n - 1) * obj.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
                "pnl": float(np.mean([e["pnl"] for e in ev])), "pnl_std": float(np.mean([e["pnl_std"] for e in ev])),
                "mean_abs_q": float(np.mean([e["mean_abs_q"] for e in ev])), "n_seeds": n,
                "best_seed": float(obj.max()), "worst_seed": float(obj.min())}
        if name == "latency":
            files = sorted((ROOT / "results" / "runs").glob("ppo_latency_obs_s[0-9].json"))
            obj = np.array([json.loads(f.read_text())["eval"]["objective"] for f in files])
            if len(obj) > 1:
                rows["PPO (sees pending quotes)"] = {
                    "objective": float(obj.mean()), "ci95": float(stats.t.ppf(0.975, len(obj) - 1) * obj.std(ddof=1) / np.sqrt(len(obj))),
                    "pnl": float(np.mean([json.loads(f.read_text())["eval"]["pnl"] for f in files])),
                    "pnl_std": float(np.mean([json.loads(f.read_text())["eval"]["pnl_std"] for f in files])),
                    "mean_abs_q": float(np.mean([json.loads(f.read_text())["eval"]["mean_abs_q"] for f in files])), "n_seeds": len(obj)}
        ref = rows["CJ (closed form)"]["objective"]
        for r in rows.values():
            r["vs_cj_pct"] = 100 * (r["objective"] / ref - 1)
        table[name] = rows

    (ROOT / "results" / "main_table.json").write_text(json.dumps(table, indent=2))
    lines = []
    for name, rows in table.items():
        lines.append(f"\n### {name}\n")
        lines.append("| Policy | Objective (95% CI) | vs CJ | PnL | PnL sd | mean abs q | seeds |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for b, r in rows.items():
            lines.append(f"| {b} | {r['objective']:.2f} ± {r['ci95']:.2f} | {r['vs_cj_pct']:+.1f}% | {r['pnl']:.2f} | "
                         f"{r['pnl_std']:.2f} | {r['mean_abs_q']:.2f} | {r['n_seeds'] or '-'} |")
    md = "\n".join(lines)
    (ROOT / "results" / "main_table.md").write_text(md)
    print(md)


if __name__ == "__main__" and "--latex" not in sys.argv:
    main()


def latex_table():
    """paper/tables/main.tex: objective (95% CI) and % vs CJ for each policy and setting."""
    table = json.loads((ROOT / "results" / "main_table.json").read_text())
    cols = ["base", "jumps", "latency", "kappa_mis", "adverse", "signal"]
    head = {"base": "None", "jumps": "Jumps", "latency": "Latency", "kappa_mis": "Fill decay", "adverse": "Adverse sel.", "signal": "Signal"}
    def row_of(rows, key):
        if key == "AS":
            return next((v for k, v in rows.items() if k.startswith("A-S")), None)
        if key == "corr":
            return next((v for k, v in rows.items() if k.startswith("CJ +")), None)
        if key == "modelbased":
            return next((v for k, v in rows.items() if k.startswith("Model-based")), None)
        if key == "cjoracle":
            return rows.get("CJ oracle (true kappa)")
        return rows.get(key)
    spec = [("Closed-form CJ", "CJ (closed form)"), ("Avellaneda--Stoikov (tuned $\\gamma$)", "AS"),
            ("Fixed depth $1/\\kappa$", "Fixed depth 1/kappa"), ("Naive correction$^a$", "corr"), ("Model-based correction$^b$", "modelbased"), ("CJ with true $\\kappa'$ (oracle)", "cjoracle"),
            ("PPO (10 seeds)", "PPO"), ("SAC, $3\\times10^5$ steps (5 seeds)", "SAC"), ("SAC, $10^6$ steps (5 seeds)", "SAC (1M steps)"), ("PPO, sees pending quotes", "PPO (sees pending quotes)"),
            ("Exact optimum (DP oracle)", "DP optimum (oracle)")]
    L = ["\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule",
         "Misspecification & " + " & ".join(head[c] for c in cols) + " \\\\", "\\midrule"]
    for lab, key in spec:
        cells = []
        for c in cols:
            r = row_of(table[c], key)
            cells.append("--" if r is None else f"{r['objective']:.2f} \\scriptsize{{({fmt_pct(r['vs_cj_pct'])}\\%)}}")
        if all(x == "--" for x in cells):
            continue
        L.append(lab + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    out = ROOT / "paper" / "tables"; out.mkdir(parents=True, exist_ok=True)
    (out / "main.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__" and "--latex" in sys.argv:
    latex_table()
