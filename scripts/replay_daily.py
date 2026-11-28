"""Replay risk and stability (held-out days) and the fixed-depth objective curve (training and held-out days).
Writes results/replay/daily.json, paper/tables/replay_risk.tex and paper/figures/replay_depth_curve.pdf."""
import glob, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import t as stats_t
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from stable_baselines3 import PPO
from mmrl.replay import ReplayVecEnv, load_days, LinearSignal
from mmrl.calibrate import calibrate, without_signal
from mmrl.baselines import CarteaJaimungalPolicy
from mmrl.dp_empirical import measure_fill_markout, EmpiricalDPPolicy
from train_replay import TRAIN, TEST, make_cfg, test_starts, SB3Replay
from replay_baselines import Fixed, Shift


def run(pol, cfg, data, sig):
    probe = ReplayVecEnv(cfg, data, sig, num_envs=1, seed=0)
    st = test_starts(probe, cfg.n_steps)
    env = ReplayVecEnv(cfg, data, sig, num_envs=len(st), seed=0, starts=st); env.reset()
    for _ in range(cfg.n_steps):
        env.step_depths(pol(env))
    s = env.episode_summary()
    return s, data["day_id"][st]


def stats(s, day):
    o = s["objective"]; dm = np.array([o[day == d].mean() for d in np.unique(day)])
    return {"objective": float(o.mean()), "pnl_sd": float(s["pnl"].std()), "mean_abs_q": float(s["mean_abs_q"].mean()),
            "days_profitable": int((dm > 0).sum()), "n_days": int(len(dm)), "worst_day": float(dm.min()), "best_day": float(dm.max()),
            "day_ci95": float(stats_t.ppf(0.975, len(dm) - 1) * dm.std(ddof=1) / np.sqrt(len(dm))), "day_means": dm.tolist()}


tr = load_days(TRAIN, "bars_100ms"); sig = LinearSignal().fit(tr); te = load_days(TEST, "bars_100ms")
px = float(np.median(tr["mid"])); depths = np.round(np.arange(0.0, 0.301, 0.02), 3)
out = {"risk": {}, "curve": {}}
for rb in [0.0, 1.0]:
    cfg = make_cfg(rb, "through"); sim, _ = calibrate(tr, cfg, sig); reb = rb * 1e-4 * px
    pols = {"Calibrated CJ": CarteaJaimungalPolicy(without_signal(sim))}
    if rb > 0:
        pols["Calibrated CJ, moved in by rebate"] = Shift(CarteaJaimungalPolicy(without_signal(sim)), reb)
    pb, pa, mb, ma = measure_fill_markout(tr, depths, h=10)
    pols["Empirical DP"] = EmpiricalDPPolicy(cfg.n_steps, cfg.phi, cfg.alpha, cfg.max_inventory, depths, pb, pa, mb, ma, rebate=reb)
    best = json.loads((ROOT / "results" / "replay" / f"baselines_through_rb{rb:g}.json").read_text())["_fixed_train_scores"]
    pols["Fixed depth (tuned)"] = Fixed(float(max(best, key=best.get)))
    res = {k: stats(*run(p, cfg, te, sig)) for k, p in pols.items()}
    # PPO: pool episodes over seeds (signal refit on mirrored training data, as in training)
    from mmrl.replay import mirror
    sigm = LinearSignal().fit(mirror(load_days(TRAIN, "bars_100ms")))
    rcfg = make_cfg(rb, "through", features="rich")
    import mmrl.replay as R
    R.ReplayVecEnv(rcfg, mirror(load_days(TRAIN, "bars_100ms")), sigm, num_envs=1, seed=0)  # sets feature standardisation
    per = [run(SB3Replay(PPO.load(f, device="cpu")), rcfg, te, sigm) for f in sorted(glob.glob(str(ROOT / "results" / "replay" / f"ppo_through_rb{rb:g}_rich_s[0-9].zip")))]
    s = {k: np.mean([p[0][k] for p in per], axis=0) for k in per[0][0]}
    s["pnl"] = np.concatenate([p[0]["pnl"] for p in per]); res["PPO trained on replay (5 seeds)"] = stats(s, per[0][1])
    res["PPO trained on replay (5 seeds)"]["pnl_sd"] = float(np.mean([p[0]["pnl"].std() for p in per]))
    out["risk"][f"{rb:g}"] = res
    for k, v in res.items():
        print(rb, k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()}, flush=True)
for rb in [0.0, 0.5, 1.0]:
    cfg = make_cfg(rb, "through"); grid = [0.02, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3]
    out["curve"][f"{rb:g}"] = {"depth": grid, "train": [stats(*run(Fixed(d), cfg, tr, sig))["objective"] for d in grid],
                               "test": [stats(*run(Fixed(d), cfg, te, sig))["objective"] for d in grid]}
(ROOT / "results" / "replay" / "daily.json").write_text(json.dumps(out, indent=1))
