"""Competing market makers.

M market makers quote in the same reference market (Brownian midprice, Bernoulli market-order
arrivals at rate lambda per side). An arriving order on a side reaches depth delta with
probability exp(-kappa delta), so it is filled by the agent quoting the *smallest* depth on that
side if it reaches that depth (ties broken uniformly at random); deeper quotes never trade.
Total order flow is the same as in the single-agent model, so competition only redistributes it.

Each maker has its own cash, inventory and Cartea-Jaimungal criterion. Observation of maker i:
[q_i / Q, 2t/T - 1, opp_bid_prev, opp_ask_prev], where the last two are the best competing depths
posted in the previous step (public information in a real book), scaled to [-1, 1].

Two modes:
  * self-play: all M makers are exposed as separate VecEnv entries (num_envs = n_games * M) and
    controlled by one shared policy;
  * best response: only maker 0 is exposed; makers 1..M-1 follow a fixed `opponent` policy.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import gymnasium as gym
from stable_baselines3.common.vec_env import VecEnv

from .env import MMConfig


class MultiMakerVecEnv(VecEnv):
    def __init__(self, cfg: MMConfig, n_games: int = 64, n_makers: int = 2, seed: Optional[int] = None,
                 opponent: Optional[Callable[[np.ndarray], np.ndarray]] = None):
        self.cfg, self.G, self.M = cfg, n_games, n_makers
        self.opponent = opponent
        self.exposed = 1 if opponent is not None else n_makers
        obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        super().__init__(n_games * self.exposed, obs_space, act_space)
        self.rng = np.random.default_rng(seed)
        self._init_state()

    # state arrays are (G, M)
    def _init_state(self):
        G, M, c = self.G, self.M, self.cfg
        self.step_idx = 0
        self.q = np.zeros((G, M))
        self.cash = np.zeros((G, M))
        self.S = np.full(G, c.s0)
        self.prev = np.full((G, M, 2), 1.0 / c.kappa)  # last posted depths
        self.ep_reward = np.zeros((G, M))
        self.ep_fills = np.zeros((G, M, 2))
        self.ep_depth = np.zeros((G, M, 2))
        self.ep_best = np.zeros((G, 2))
        self.ep_abs_q = np.zeros((G, M))

    @property
    def t(self):
        return self.step_idx * self.cfg.dt

    def to_action(self, d):
        return np.clip(d, 0, self.cfg.max_depth) / self.cfg.max_depth * 2 - 1

    def to_depth(self, a):
        return (np.clip(a, -1, 1) + 1) * 0.5 * self.cfg.max_depth

    def all_obs(self) -> np.ndarray:
        """(G, M, 4) observations for every maker."""
        c, G, M = self.cfg, self.G, self.M
        obs = np.zeros((G, M, 4), dtype=np.float32)
        obs[..., 0] = self.q / c.max_inventory
        obs[..., 1] = 2 * self.t / c.terminal_time - 1
        if M == 1:
            obs[..., 2:] = 1.0  # no competitor: as if the competing quote were at max depth
            return obs
        for i in range(M):
            others = np.delete(self.prev, i, axis=1)  # (G, M-1, 2)
            obs[:, i, 2:] = self.to_action(others.min(axis=1))
        return obs

    def _exposed_obs(self):
        o = self.all_obs()
        return o[:, : self.exposed].reshape(-1, 4)

    def step_depths(self, depths: np.ndarray):
        """depths: (G, M, 2). Returns rewards (G, M) and done flag."""
        c, G, M, rng = self.cfg, self.G, self.M, self.rng
        dt = c.dt
        d = np.clip(depths, 0.0, c.max_depth)
        # makers at the inventory limit do not quote on that side
        d[..., 0] = np.where(self.q >= c.max_inventory, np.inf, d[..., 0])
        d[..., 1] = np.where(self.q <= -c.max_inventory, np.inf, d[..., 1])
        wealth_before = self.cash + self.q * self.S[:, None]
        fills = np.zeros((G, M, 2), dtype=bool)
        for side in (0, 1):
            ds = d[..., side] + 1e-12 * rng.random((G, M))  # random tie-break
            winner = np.argmin(ds, axis=1)
            best = ds[np.arange(G), winner]
            hit = (rng.random(G) < c.arrival_rate * dt) & (rng.random(G) < np.exp(-c.kappa * np.where(np.isfinite(best), best, 1e9)))
            fills[np.arange(G), winner, side] = hit
            self.ep_best[:, side] += np.where(np.isfinite(best), best, c.max_depth)
        dd = np.where(np.isfinite(d), d, 0.0)
        self.cash += fills[..., 1] * (self.S[:, None] + dd[..., 1]) - fills[..., 0] * (self.S[:, None] - dd[..., 0])
        self.q += fills[..., 0].astype(float) - fills[..., 1].astype(float)
        self.S = self.S + c.sigma * np.sqrt(dt) * rng.standard_normal(G)
        self.step_idx += 1
        reward = self.cash + self.q * self.S[:, None] - wealth_before - c.phi * self.q**2 * dt
        done = self.step_idx >= c.n_steps
        if done:
            reward = reward - c.alpha * self.q**2
        self.prev = np.where(np.isfinite(d), d, c.max_depth)
        self.ep_reward += reward
        self.ep_fills += fills
        self.ep_depth += self.prev
        self.ep_abs_q += np.abs(self.q)
        return reward, done

    def summary(self):
        c = self.cfg
        return {
            "objective": self.ep_reward.copy(),  # (G, M)
            "pnl": self.cash + self.q * self.S[:, None],
            "fills": self.ep_fills.sum(-1),
            "mean_depth": self.ep_depth.mean(-1) / c.n_steps,
            "best_depth": self.ep_best.mean(-1) / c.n_steps,  # average best quote (taker's cost)
            "mean_abs_q": self.ep_abs_q / c.n_steps,
        }

    # ------------------------------------------------------------ VecEnv API
    def reset(self):
        self._init_state()
        return self._exposed_obs()

    def step_async(self, actions):
        self._actions = np.asarray(actions, dtype=np.float64).reshape(self.G, self.exposed, 2)

    def step_wait(self):
        depths = np.zeros((self.G, self.M, 2))
        depths[:, : self.exposed] = self.to_depth(self._actions)
        if self.opponent is not None:
            o = self.all_obs()
            for i in range(1, self.M):
                depths[:, i] = self.opponent(o[:, i])
        r, done = self.step_depths(depths)
        rew = r[:, : self.exposed].reshape(-1).astype(np.float32)
        dones = np.full(self.num_envs, done)
        if done:
            term = self._exposed_obs()
            ep = self.ep_reward[:, : self.exposed].reshape(-1)
            infos = [{"terminal_observation": term[k], "episode": {"r": float(ep[k]), "l": self.cfg.n_steps}}
                     for k in range(self.num_envs)]
            obs = self.reset()
        else:
            infos = [{} for _ in range(self.num_envs)]
            obs = self._exposed_obs()
        return obs, rew, dones, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self, method_name)(*args, **kwargs)] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs


def rollout_multi(policies, cfg: MMConfig, n_games=10_000, seed=12345):
    """policies: list of M callables obs(G,4)->depths(G,2)."""
    M = len(policies)
    env = MultiMakerVecEnv(cfg, n_games, M, seed)
    env.reset()
    for _ in range(cfg.n_steps):
        o = env.all_obs()
        d = np.stack([policies[i](o[:, i]) for i in range(M)], axis=1)
        env.step_depths(d)
    return env.summary()
