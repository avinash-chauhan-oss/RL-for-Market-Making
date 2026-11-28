"""Appendix table: closed-form CJ value vs simulated CJ objective, for several phi."""
import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmrl.presets import PRESETS  # noqa: E402
from mmrl.baselines import CarteaJaimungalPolicy, FixedSpreadPolicy  # noqa: E402
from mmrl.evaluate import rollout, summarise  # noqa: E402

rows = []
for phi in [0.01, 0.1, 0.5, 1.0]:
    cfg = dataclasses.replace(PRESETS["base"], phi=phi)
    cj = CarteaJaimungalPolicy(cfg)
    r = summarise(rollout(cj, cfg, 20_000, 10_000))
    f = summarise(rollout(FixedSpreadPolicy(cfg), cfg, 20_000, 10_000))
    h = float(cj.h[0][cfg.max_inventory])
    rows.append((phi, h, r["objective"], 1.96 * r["objective_se"], 100 * (r["objective"] / h - 1), f["objective"]))

out = ROOT / "paper" / "tables"
out.mkdir(parents=True, exist_ok=True)
lines = [r"\begin{table}[h]", r"\centering",
         r"\caption{Closed-form CJ value $h(0,0)$ versus the simulated mean objective of the CJ policy (20{,}000 episodes, 95\% interval), and the fixed-depth ($1/\kappa$) quoter for reference.}",
         r"\label{tab:sanity}", r"\begin{tabular}{rrrrr}", r"\toprule",
         r"$\phi$ & $h(0,0)$ & Simulated CJ & Gap & Fixed depth \\", r"\midrule"]
for phi, h, o, ci, gap, fx in rows:
    lines.append(f"{phi:g} & {h:.2f} & {o:.2f} $\\pm$ {ci:.2f} & {gap:+.1f}\\% & {fx:.2f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(out / "sanity.tex").write_text("\n".join(lines))
print("\n".join(lines))
