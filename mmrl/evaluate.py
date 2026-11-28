"""Evaluate depth policies on common random numbers."""
from __future__ import annotations

import numpy as np

from .env import MMConfig, MarketMakingVecEnv


def rollout(policy, cfg: MMConfig, n_episodes: int = 10_000, seed: int = 12345):
    """Run `n_episodes` parallel episodes. The same seed gives every policy the same
    random numbers (arrivals, fill draws, price shocks), which reduces comparison noise."""
    env = MarketMakingVecEnv(cfg, num_envs=n_episodes, seed=seed)
    env.reset()
    for _ in range(cfg.n_steps):
        env.step_depths(policy(env))
    return env.episode_summary()


def summarise(summ: dict) -> dict:
    n = len(summ["objective"])
    out = {}
    for k, v in summ.items():
        out[k] = float(np.mean(v))
    out["objective_se"] = float(np.std(summ["objective"]) / np.sqrt(n))
    out["pnl_std"] = float(np.std(summ["pnl"]))
    out["pnl_se"] = float(np.std(summ["pnl"]) / np.sqrt(n))
    out["terminal_abs_q"] = float(np.mean(np.abs(summ["terminal_q"])))
    out["n_episodes"] = n
    return out
