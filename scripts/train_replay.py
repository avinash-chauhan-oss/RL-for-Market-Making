"""Train PPO on historical replay (training days) and evaluate on held-out days.

Usage: python scripts/train_replay.py --seed 0 --rebate_bp 0 --fill_rule through --steps 5000000
Outputs results/replay/ppo_<rule>_rb<rebate>_s<seed>.{zip,json}.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize
from mmrl.replay import ReplayConfig, ReplayVecEnv, load_days, LinearSignal, mirror

TRAIN = [str(d.date()) for d in pd.date_range("2024-03-04", "2024-03-17")]
TEST = [str(d.date()) for d in pd.date_range("2024-03-18", "2024-03-30")]


def make_cfg(rebate_bp, rule, n_steps=600, features="basic"):
    return ReplayConfig(n_steps=n_steps, features=features, phi=1e-5, alpha=1e-3, max_depth=0.3, maker_fee=-rebate_bp * 1e-4, fill_rule=rule)


def test_starts(env, every=600):
    """Non-overlapping episode starts covering the held-out days (identical for every policy)."""
    v = env.valid
    out, last = [], -10**12
    for s in v:
        if s >= last + every:
            out.append(s); last = s
    return np.array(out)


def evaluate(policy, cfg, data, sig):
    probe = ReplayVecEnv(cfg, data, sig, num_envs=1, seed=0)
    starts = test_starts(probe, cfg.n_steps)
    env = ReplayVecEnv(cfg, data, sig, num_envs=len(starts), seed=0, starts=starts)
    env.reset()
    for _ in range(cfg.n_steps):
        env.step_depths(policy(env))
    s = env.episode_summary()
    o = s["objective"]
    return {"objective": float(o.mean()), "ci95": float(1.96 * o.std(ddof=1) / np.sqrt(len(o))), "n_episodes": int(len(o)),
            "pnl": float(s["pnl"].mean()), "pnl_std": float(s["pnl"].std()), "fills": float((s["fills_bid"] + s["fills_ask"]).mean()),
            "mean_abs_q": float(s["mean_abs_q"].mean()), "depth_bid": float(s["mean_depth_bid"].mean()),
            "depth_ask": float(s["mean_depth_ask"].mean()), "per_episode": o.tolist()}


class SB3Replay:
    def __init__(self, model): self.m = model
    def __call__(self, env):
        a, _ = self.m.predict(env._obs(), deterministic=True)
        return env.action_to_depth(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rebate_bp", type=float, default=0.0)
    p.add_argument("--fill_rule", default="through")
    p.add_argument("--steps", type=int, default=5_000_000)
    p.add_argument("--n_envs", type=int, default=64)
    p.add_argument("--tag", default="")
    p.add_argument("--log_std", type=float, default=-1.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n_epochs", type=int, default=10)
    p.add_argument("--features", default="basic")
    p.add_argument("--no_mirror", action="store_true")
    p.add_argument("--gae", type=float, default=0.95)
    p.add_argument("--val", action="store_true", help="train Mar 4-14, evaluate on Mar 15-17 (hyperparameter selection)")
    a = p.parse_args()
    torch.set_num_threads(1); torch.manual_seed(a.seed); np.random.seed(a.seed)
    cfg = make_cfg(a.rebate_bp, a.fill_rule, features=a.features)
    tr = load_days(TRAIN[:-3] if a.val else TRAIN, "bars_100ms")
    if not a.no_mirror:
        tr = mirror(tr)
    sig = LinearSignal().fit(tr)
    venv = VecNormalize(ReplayVecEnv(cfg, tr, sig, num_envs=a.n_envs, seed=a.seed), norm_obs=False, norm_reward=True, gamma=1.0)
    model = PPO("MlpPolicy", venv, n_steps=cfg.n_steps, batch_size=2400, gamma=1.0, gae_lambda=a.gae,
                n_epochs=a.n_epochs, learning_rate=a.lr, policy_kwargs=dict(net_arch=[64, 64], log_std_init=a.log_std), seed=a.seed, device="cpu", verbose=0)
    t0 = time.time(); model.learn(total_timesteps=a.steps); sec = time.time() - t0
    del tr, venv
    te = load_days(TRAIN[-3:] if a.val else TEST, "bars_100ms")
    res = evaluate(SB3Replay(model), cfg, te, sig)
    name = f"ppo_{a.fill_rule}_rb{a.rebate_bp:g}{'_rich' if a.features == 'rich' else ''}_s{a.seed}{a.tag}{'_val' if a.val else ''}"
    out = ROOT / "results" / "replay"; out.mkdir(parents=True, exist_ok=True)
    model.save(out / f"{name}.zip")
    (out / f"{name}.json").write_text(json.dumps({"args": vars(a), "train_sec": sec, "signal_coef": sig.coef.tolist(),
                                                  "signal_r2": sig.r2, "test": res}, indent=1))
    print(f"{name}: test obj {res['objective']:.3f} ± {res['ci95']:.3f} fills {res['fills']:.1f} depth "
          f"{res['depth_bid']:.3f}/{res['depth_ask']:.3f} train {sec/60:.1f} min")
