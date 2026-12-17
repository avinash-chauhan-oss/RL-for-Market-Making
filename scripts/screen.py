"""Screening diagnostic: attainable gain Delta V = V* - V(CJ) versus what PPO captures, over
every setting where the exact optimum is computable (main grid and sweeps; latency excluded).

Writes results/screen.json. Usage: python scripts/screen.py
"""
import dataclasses
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmrl.baselines import CarteaJaimungalPolicy  # noqa: E402
from mmrl.dp import DPPolicy  # noqa: E402
from mmrl.evaluate import rollout  # noqa: E402
from mmrl.presets import BASELINE_ASSUMED, PRESETS  # noqa: E402

N_EVAL, SEED = 20_000, 10_000
points = [("base", None, None), ("jumps", None, None), ("adverse", None, None), ("kappa_mis", None, None), ("signal", None, None)]
points += [("adverse", "adverse_impact", v) for v in [0.05, 0.2, 0.3]]
points += [("kappa_mis", "kappa", v) for v in [0.75, 1.25, 2.0]]
points += [("signal", "signal_beta", v) for v in [5.0, 20.0, 40.0]]

rows = []
for preset, key, val in points:
    cfg = PRESETS[preset] if key is None else dataclasses.replace(PRESETS[preset], **{key: val})
    cj = CarteaJaimungalPolicy(cfg, **BASELINE_ASSUMED)
    v_cj = rollout(cj, cfg, N_EVAL, seed=SEED)["objective"].mean()
    v_dp = rollout(DPPolicy(cfg), cfg, N_EVAL, seed=SEED)["objective"].mean()
    pat = f"ppo_{preset}_s?.json" if key is None else f"ppo_{preset}_s?_sw_{key}{val}.json"
    objs = [json.load(open(f))["eval"]["objective"] for f in sorted(glob.glob(str(ROOT / "results" / "runs" / pat)))]
    objs = np.array(objs)
    rows.append(dict(preset=preset, key=key, value=val, v_cj=float(v_cj), v_dp=float(v_dp), ppo=float(objs.mean()),
                     ppo_ci=float(2.0 * objs.std(ddof=1) / np.sqrt(len(objs))) if len(objs) > 1 else None,
                     n_seeds=len(objs),
                     gap_pct=float(100 * (v_dp - v_cj) / v_cj), gain_pct=float(100 * (objs.mean() - v_cj) / v_cj),
                     shortfall_pct=float(100 * (v_dp - objs.mean()) / v_dp)))
    r = rows[-1]
    print(f"{preset:10s} {key} {val}: gap {r['gap_pct']:7.2f}%  ppo gain {r['gain_pct']:7.2f}%  shortfall {r['shortfall_pct']:5.2f}%  seeds {len(objs)}", flush=True)
(ROOT / "results" / "screen.json").write_text(json.dumps(rows, indent=1))
