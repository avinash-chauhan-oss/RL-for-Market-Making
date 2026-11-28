"""Train one RL agent on one preset and evaluate it against the closed-form baselines.

Usage: python scripts/train.py --algo ppo --preset base --seed 0 --steps 1000000
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.vec_env import VecNormalize  # noqa: E402

from mmrl.env import MarketMakingVecEnv  # noqa: E402
from mmrl.presets import PRESETS  # noqa: E402
from mmrl.baselines import SB3Policy  # noqa: E402
from mmrl.evaluate import rollout, summarise  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
p.add_argument("--preset", default="base")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=1_000_000)
p.add_argument("--n_envs", type=int, default=64)
p.add_argument("--eval_episodes", type=int, default=20_000)
p.add_argument("--tag", default="")
p.add_argument("--set", nargs="*", default=[], help="override config fields, e.g. adverse_impact=0.2")
args = p.parse_args()

torch.set_num_threads(1)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
import dataclasses
cfg = PRESETS[args.preset]
if args.set:
    kv = {k: type(getattr(cfg, k))(v) for k, v in (x.split("=") for x in args.set)}
    cfg = dataclasses.replace(cfg, **kv)
venv = MarketMakingVecEnv(cfg, num_envs=args.n_envs, seed=args.seed)
venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=1.0)

policy_kwargs = dict(net_arch=[64, 64])
if args.algo == "ppo":
    model = PPO(
        "MlpPolicy",
        venv,
        n_steps=cfg.n_steps,  # one full episode per env per update
        batch_size=1600,
        n_epochs=10,
        gamma=1.0,
        gae_lambda=0.95,
        learning_rate=3e-4,
        ent_coef=0.0,
        policy_kwargs=dict(**policy_kwargs, log_std_init=-1.0),
        seed=args.seed,
        device="cpu",
        verbose=0,
    )
else:
    model = SAC(
        "MlpPolicy",
        venv,
        buffer_size=1_000_000,
        batch_size=512,
        gamma=0.999,
        learning_rate=3e-4,
        train_freq=1,
        gradient_steps=max(1, args.n_envs // 8),
        learning_starts=10_000,
        policy_kwargs=dict(net_arch=[256, 256]),
        seed=args.seed,
        device="cpu",
        verbose=0,
    )

t0 = time.time()
model.learn(total_timesteps=args.steps)
train_sec = time.time() - t0

res = summarise(rollout(SB3Policy(model), cfg, args.eval_episodes, seed=10_000 + 0))
name = f"{args.algo}_{args.preset}_s{args.seed}{args.tag}"
outdir = ROOT / "results" / "runs"
outdir.mkdir(parents=True, exist_ok=True)
model.save(outdir / f"{name}.zip")
(outdir / f"{name}.json").write_text(
    json.dumps({"args": vars(args), "train_sec": train_sec, "eval": res, "config": cfg.to_dict()}, indent=2)
)
print(f"{name}: objective {res['objective']:.3f} ± {1.96*res['objective_se']:.3f}  pnl {res['pnl']:.3f}  "
      f"sd {res['pnl_std']:.3f}  |q| {res['mean_abs_q']:.3f}  train {train_sec/60:.1f} min")
