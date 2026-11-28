"""Robustness matrix: agents trained in one market, evaluated in others.

Rows: training setting (PPO, seeds 0-9 averaged). Columns: test markets that differ in fill decay
and adverse impact. Also reports CJ (closed form, reference parameters) and the DP optimum of each
test market. Writes results/transfer.json and paper/tables/transfer.tex.
"""
import dataclasses
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stable_baselines3 import PPO  # noqa: E402

from mmrl.presets import PRESETS, BASELINE_ASSUMED  # noqa: E402
from mmrl.baselines import CarteaJaimungalPolicy, SB3Policy  # noqa: E402
from mmrl.dp import DPPolicy  # noqa: E402
from mmrl.evaluate import rollout, summarise  # noqa: E402

base = PRESETS["base"]
TESTS = {
    "$\\kappa'=0.75$": dataclasses.replace(base, kappa=0.75),
    "$\\kappa'=1.0$": dataclasses.replace(base, kappa=1.0),
    "reference": base,
    "$\\kappa'=2.0$": dataclasses.replace(base, kappa=2.0),
    "$\\varepsilon=0.2$": dataclasses.replace(base, adverse_impact=0.2),
}
TRAIN = {"Reference model": "base", "$\\kappa'=1.0$": "kappa_mis", "$\\varepsilon=0.1$": "adverse", "Randomised": "randomized"}
N = 10_000

res = {"CJ (closed form)": {}, "DP optimum": {}}
for tname, cfg in TESTS.items():
    res["CJ (closed form)"][tname] = (summarise(rollout(CarteaJaimungalPolicy(cfg, **BASELINE_ASSUMED), cfg, N, 20_000))["objective"], 0.0)
    res["DP optimum"][tname] = (summarise(rollout(DPPolicy(cfg), cfg, N, 20_000))["objective"], 0.0)
for rname, preset in TRAIN.items():
    files = sorted(glob.glob(str(ROOT / "results" / "runs" / f"ppo_{preset}_s[0-9].zip")))
    if not files:
        continue
    models = [PPO.load(f, device="cpu") for f in files]
    res[f"PPO: {rname}"] = {}
    for tname, cfg in TESTS.items():
        v = np.array([summarise(rollout(SB3Policy(m), cfg, N, 20_000))["objective"] for m in models])
        res[f"PPO: {rname}"][tname] = (float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v))))
    print(rname, {k: round(v[0], 2) for k, v in res[f"PPO: {rname}"].items()})

(ROOT / "results" / "transfer.json").write_text(json.dumps(res, indent=2))
cols = list(TESTS)
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Robustness: mean objective when policies are evaluated in markets other than the one they were trained in (PPO: mean over 10 seeds, $\pm$ 95\% interval). Columns vary the true fill decay $\kappa'$ (the reference is $\kappa=1.5$) or add adverse impact $\varepsilon$. Bold marks the best non-oracle policy in each column.}",
         r"\label{tab:transfer}", r"\small", r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
         "Policy (trained on) & " + " & ".join(cols) + r" \\", r"\midrule"]
best = {c: max(v[c][0] for k, v in res.items() if k != "DP optimum") for c in cols}
for k, v in res.items():
    if k == "DP optimum":
        continue
    cells = []
    for c in cols:
        m, e = v[c]
        s = f"{m:.1f}" + (f" $\\pm$ {e:.1f}" if e else "")
        cells.append(r"\textbf{" + s + "}" if abs(m - best[c]) < 1e-9 else s)
    lines.append(k + " & " + " & ".join(cells) + r" \\")
lines.append(r"\midrule")
lines.append("DP optimum (oracle) & " + " & ".join(f"{res['DP optimum'][c][0]:.1f}" for c in cols) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
out = ROOT / "paper" / "tables"
out.mkdir(parents=True, exist_ok=True)
(out / "transfer.tex").write_text("\n".join(lines))
print("\n".join(lines))
