"""Model-based corrections and risk-adjusted comparison (journal revision).

1. Model-based optimal corrections for the adverse-selection and alpha-signal settings
   (exact impact-aware CJ; first-order CJ alpha solution) and their sensitivity to
   mis-estimated model parameters.
2. Risk: certainty equivalents under CARA utility and the mean-sd trade-off as the inventory
   aversion phi varies, for CJ, the model-based policies, the DP optimum and PPO.

Writes results/model_based.json. Usage: python scripts/model_based.py
"""
import dataclasses
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stable_baselines3 import PPO  # noqa: E402

from mmrl.baselines import (AlphaCJPolicy, CarteaJaimungalPolicy, ImpactAwareCJPolicy,  # noqa: E402
                            ImpactCJPolicy, SB3Policy, SignalSkewCJPolicy)
from mmrl.dp import DPPolicy  # noqa: E402
from mmrl.evaluate import rollout  # noqa: E402
from mmrl.presets import PRESETS  # noqa: E402

N_EVAL, SEED = 20_000, 10_000
GAMMAS = [0.005, 0.01, 0.02, 0.05, 0.1]


def stats(summ):
    obj, pnl = summ["objective"], summ["pnl"]
    out = dict(objective=float(obj.mean()), objective_ci=float(1.96 * obj.std() / np.sqrt(len(obj))),
               pnl=float(pnl.mean()), pnl_sd=float(pnl.std()), mean_abs_q=float(summ["mean_abs_q"].mean()))
    out["sharpe"] = out["pnl"] / out["pnl_sd"]
    k = max(1, int(0.05 * len(pnl)))
    out["cvar_5"] = float(np.sort(pnl)[:k].mean())  # expected PnL in the worst 5% of episodes
    out["map"] = out["mean_abs_q"]  # mean absolute position (Cartea & Jaimungal 2015)
    for g in GAMMAS:  # CARA certainty equivalent of terminal PnL
        out[f"ce_{g}"] = float(-(logsumexp(-g * pnl) - np.log(len(pnl))) / g)
    return out


def ev(policy, cfg):
    return stats(rollout(policy, cfg, N_EVAL, seed=SEED))


def ppo_seeds(pattern, cfg):
    rows = []
    for z in sorted(glob.glob(str(ROOT / "results" / "runs" / pattern))):
        rows.append(ev(SB3Policy(PPO.load(z, device="cpu")), cfg))
    if not rows:
        return None
    keys = rows[0].keys()
    agg = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    obj = np.array([r["objective"] for r in rows])
    agg["objective_ci"] = float(2.776 * obj.std(ddof=1) / np.sqrt(len(obj))) if len(obj) > 1 else float("nan")
    agg["n_seeds"] = len(rows)
    return agg


out = {}
# ---------------------------------------------------------------- 1. model-based corrections
adv, sig = PRESETS["adverse"], PRESETS["signal"]
out["adverse"] = {"CJ": ev(CarteaJaimungalPolicy(adv), adv), "CJ + impact widening": ev(ImpactAwareCJPolicy(adv), adv),
                  "Impact-aware CJ (exact)": ev(ImpactCJPolicy(adv), adv), "DP optimum": ev(DPPolicy(adv), adv)}
out["signal"] = {"CJ": ev(CarteaJaimungalPolicy(sig), sig), "CJ + signal skew": ev(SignalSkewCJPolicy(sig), sig),
                 "CJ alpha (first order)": ev(AlphaCJPolicy(sig), sig)}
dp_sig = DPPolicy(sig)
out["signal"]["DP optimum"] = ev(dp_sig, sig)
print("main done", flush=True)

# parameter error: model-based policies built on wrong parameters, evaluated in the true market
out["param_error"] = {"signal_beta": {}, "signal_theta": {}, "adverse_impact": {}}
for b in [5.0, 7.5, 12.5, 15.0, 20.0]:
    out["param_error"]["signal_beta"][b] = ev(AlphaCJPolicy(dataclasses.replace(sig, signal_beta=b)), sig)
for th in [2.5, 10.0]:
    # the practitioner mis-estimates the mean-reversion speed but uses the observed signal
    out["param_error"]["signal_theta"][th] = ev(AlphaCJPolicy(dataclasses.replace(sig, signal_theta=th)), sig)
for e in [0.0, 0.05, 0.2, 0.3]:
    out["param_error"]["adverse_impact"][e] = ev(ImpactCJPolicy(adv, impact=e), adv)
print("param error done", flush=True)

# signal strength sweep: first-order solution vs DP
out["beta_sweep"] = {}
for b in [5.0, 10.0, 20.0, 40.0]:
    c = dataclasses.replace(sig, signal_beta=b)
    out["beta_sweep"][b] = {"CJ": ev(CarteaJaimungalPolicy(c), c), "CJ alpha (first order)": ev(AlphaCJPolicy(c), c),
                            "DP optimum": ev(DPPolicy(c), c)}
print("beta sweep done", flush=True)

# ---------------------------------------------------------------- 2. risk
out["risk"] = {}
for phi in [0.1, 0.5, 2.0, 10.0, 50.0]:
    c = dataclasses.replace(sig, phi=phi)
    r = {"CJ": ev(CarteaJaimungalPolicy(c), c), "CJ + signal skew": ev(SignalSkewCJPolicy(c), c),
         "CJ alpha (first order)": ev(AlphaCJPolicy(c), c), "DP optimum": ev(DPPolicy(c), c)}
    pat = "ppo_signal_s?.zip" if phi == 0.5 else f"ppo_signal_s?_phi{phi}.zip"
    p = ppo_seeds(pat, c)
    if p:
        r["PPO"] = p
    out["risk"][phi] = r
    print("risk", phi, flush=True)

(ROOT / "results" / "model_based.json").write_text(json.dumps(out, indent=1))
print("written")
