"""Week-1 sanity checks on the closed-form model (no misspecification).

1. The Cartea-Jaimungal closed-form value h(0, 0) should match the simulated mean objective
   of the CJ policy (up to time-discretisation error).
2. CJ should beat A-S (any gamma) and fixed-spread quoters on the CJ criterion.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmrl.env import MMConfig  # noqa: E402
from mmrl.baselines import CarteaJaimungalPolicy, AvellanedaStoikovPolicy, FixedSpreadPolicy  # noqa: E402
from mmrl.evaluate import rollout, summarise  # noqa: E402

cfg = MMConfig()
N = 20_000
rows = {}
cj = CarteaJaimungalPolicy(cfg)
rows["CJ optimal"] = summarise(rollout(cj, cfg, N))
print("closed-form value h(0,0) =", round(float(cj.h[0][cfg.max_inventory]), 3))
for g in [0.01, 0.1, 0.5]:
    rows[f"A-S gamma={g}"] = summarise(rollout(AvellanedaStoikovPolicy(cfg, gamma=g), cfg, N))
for d in [0.5, 1 / cfg.kappa, 1.0]:
    rows[f"Fixed depth={d:.3f}"] = summarise(rollout(FixedSpreadPolicy(cfg, d), cfg, N))

hdr = f"{'policy':22s} {'objective':>16s} {'PnL':>8s} {'PnL sd':>7s} {'fills b/a':>11s} {'|q| avg':>7s} {'|q_T|':>6s}"
print(hdr)
for k, r in rows.items():
    print(
        f"{k:22s} {r['objective']:9.3f} ± {1.96*r['objective_se']:.3f} {r['pnl']:8.3f} {r['pnl_std']:7.3f} "
        f"{r['fills_bid']:5.1f}/{r['fills_ask']:5.1f} {r['mean_abs_q']:7.3f} {r['terminal_abs_q']:6.3f}"
    )
out = Path(__file__).resolve().parents[1] / "results" / "sanity_baselines.json"
out.write_text(json.dumps({"config": cfg.to_dict(), "h00": float(cj.h[0][cfg.max_inventory]), "rows": rows}, indent=2))
