"""Evaluate model-based and heuristic baselines on held-out replay days.

Everything is fitted on training days (Mar 4-17): signal, calibrated simulator (CJ, DP+signal),
empirical fill/markout curves (EmpiricalDP) and the best fixed depth. Writes
results/replay/baselines_<rule>_rb<rebate>.json and results/replay/calibration.json.
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from mmrl.replay import ReplayVecEnv, load_days, LinearSignal
from mmrl.calibrate import calibrate, without_signal
from mmrl.baselines import CarteaJaimungalPolicy
from mmrl.dp import DPPolicy
from mmrl.dp_empirical import measure_fill_markout, EmpiricalDPPolicy
from train_replay import TRAIN, TEST, make_cfg, evaluate


class Fixed:
    def __init__(s, d): s.d = d
    def __call__(s, env): return np.full((env.num_envs, 2), s.d)


class Shift:  # quote `by` closer to the mid (model optimum net of a per-fill rebate)
    def __init__(s, pol, by): s.p, s.by = pol, by
    def __call__(s, env): return np.maximum(s.p(env) - s.by, 0.0)


def train_score(pol, cfg, data, sig, n=3000):
    env = ReplayVecEnv(cfg, data, sig, num_envs=n, seed=123); env.reset()
    for _ in range(cfg.n_steps): env.step_depths(pol(env))
    return float(env.episode_summary()["objective"].mean())


if __name__ == "__main__":
    out = ROOT / "results" / "replay"; out.mkdir(parents=True, exist_ok=True)
    tr = load_days(TRAIN, "bars_100ms"); sig = LinearSignal().fit(tr)
    te = load_days(TEST, "bars_100ms")
    depths = np.round(np.arange(0.0, 0.301, 0.02), 3)
    px = float(np.median(tr["mid"]))
    calib_done = False
    # optional: python scripts/replay_baselines.py RULE RB [RB ...]  (e.g. through -1 -2 for maker fees)
    rules = [sys.argv[1]] if len(sys.argv) > 2 else ["through", "at"]
    rebates = [float(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else [0.0, 0.25, 0.5, 1.0]
    calib_done = len(sys.argv) > 2
    for rule in rules:
        for rb in rebates:
            cfg = make_cfg(rb, rule)
            sim, info = calibrate(tr, cfg, sig)
            if not calib_done:
                (out / "calibration.json").write_text(json.dumps(info, indent=1)); calib_done = True
            reb = rb * 1e-4 * px
            pols = {"CJ (calibrated)": CarteaJaimungalPolicy(without_signal(sim)),
                    "DP + signal (calibrated)": DPPolicy(sim)}
            if rb != 0:  # move quotes in by a rebate, or out by a fee
                pols = {**pols, **{k + " net of rebate": Shift(v, reb) for k, v in pols.items()}}
            pb, pa, mb, ma = measure_fill_markout(tr, depths, h=10, rule=rule)
            pols["Empirical DP (fills + markouts)"] = EmpiricalDPPolicy(cfg.n_steps, cfg.phi, cfg.alpha, cfg.max_inventory,
                                                                       depths, pb, pa, mb, ma, rebate=reb)
            grid = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
            sc = {d: train_score(Fixed(d), cfg, tr, sig) for d in grid}
            best = max(sc, key=sc.get)
            pols[f"Fixed depth (tuned: {best})"] = Fixed(best)
            res = {}
            for k, pol in pols.items():
                r = evaluate(pol, cfg, te, sig); r.pop("per_episode") if k != "CJ (calibrated)" else None
                res[k] = r
                print(f"{rule} rb{rb:g} {k}: {r['objective']:.3f} ± {r['ci95']:.3f} fills {r['fills']:.1f} |q| {r['mean_abs_q']:.2f}", flush=True)
            res["_fixed_train_scores"] = sc
            (out / f"baselines_{rule}_rb{rb:g}.json").write_text(json.dumps(res, indent=1))
