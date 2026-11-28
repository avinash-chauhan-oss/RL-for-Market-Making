"""Competing market makers: self-play PPO, and best-response training against a frozen policy.

  python scripts/train_multi.py --mode selfplay --makers 2 --seed 0
  python scripts/train_multi.py --mode br --against results/multi/selfplay_m2_s0.zip --seed 0
  python scripts/train_multi.py --mode br --against cj --seed 0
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
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import VecNormalize  # noqa: E402

from mmrl.presets import PRESETS  # noqa: E402
from mmrl.multi import MultiMakerVecEnv, rollout_multi  # noqa: E402
from mmrl.baselines import CarteaJaimungalPolicy  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["selfplay", "br"], default="selfplay")
p.add_argument("--makers", type=int, default=2)
p.add_argument("--against", default="", help="'cj', 'cj0' (zero markup) or a path to a self-play model")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=10_000_000)
args = p.parse_args()
torch.set_num_threads(1)
torch.manual_seed(args.seed)
cfg = PRESETS["base"]
OUT = ROOT / "results" / "multi"
OUT.mkdir(parents=True, exist_ok=True)


def cj_obs_policy(markup=1.0):
    cj = CarteaJaimungalPolicy(cfg)

    def f(obs):
        q = np.rint(obs[:, 0] * cfg.max_inventory)
        k = int(round((obs[0, 1] + 1) / 2 * cfg.n_steps))
        d = cj.depths_at(q, k)
        return d - (1 - markup) / cfg.kappa
    return f


def model_policy(model):
    def f(obs):
        a, _ = model.predict(obs, deterministic=True)
        return (np.clip(a, -1, 1) + 1) * 0.5 * cfg.max_depth
    return f


opponent = None
if args.mode == "br":
    if args.against == "cj":
        opponent = cj_obs_policy(1.0)
    elif args.against == "cj0":
        opponent = cj_obs_policy(0.0)
    else:
        opponent = model_policy(PPO.load(args.against, device="cpu"))

n_games = 64 if args.mode == "selfplay" else 64
venv = MultiMakerVecEnv(cfg, n_games, args.makers, seed=args.seed, opponent=opponent)
venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=1.0)
n_env = venv.num_envs
model = PPO("MlpPolicy", venv, n_steps=cfg.n_steps, batch_size=n_env * cfg.n_steps // 8, n_epochs=10, gamma=1.0,
            gae_lambda=0.95, learning_rate=3e-4, policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.0),
            seed=args.seed, device="cpu", verbose=0)
t0 = time.time()
model.learn(total_timesteps=args.steps)
secs = time.time() - t0

tag = f"{args.mode}_m{args.makers}" + (f"_vs_{Path(args.against).stem}" if args.mode == "br" else "") + f"_s{args.seed}"
model.save(OUT / f"{tag}.zip")
me = model_policy(model)
pols = [me] + ([opponent] * (args.makers - 1) if opponent else [me] * (args.makers - 1))
s = rollout_multi(pols, cfg, 10_000, seed=777)
res = {
    "objective_per_maker": s["objective"].mean(0).tolist(),
    "objective_se": (s["objective"].std(0) / np.sqrt(len(s["objective"]))).tolist(),
    "mean_depth_per_maker": s["mean_depth"].mean(0).tolist(),
    "best_depth": float(s["best_depth"].mean()),
    "fills_per_maker": s["fills"].mean(0).tolist(),
    "mean_abs_q": s["mean_abs_q"].mean(0).tolist(),
    "train_sec": secs, "args": vars(args),
}
(OUT / f"{tag}.json").write_text(json.dumps(res, indent=2))
print(tag, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in res.items() if k != "args"}))
