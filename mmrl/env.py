"""Vectorised limit-order market-making environment.

Dynamics follow the Avellaneda-Stoikov / Cartea-Jaimungal model as implemented in mbt_gym
(Jerome et al.): Brownian midprice, Poisson market-order arrivals on each side, and an
exponential fill probability exp(-kappa * depth). The agent chooses bid and ask depths each
step and is rewarded with the Cartea-Jaimungal running criterion

    r_t = d(cash + q S) - phi * q^2 * dt,     with a terminal penalty  -alpha * q_T^2.

Every assumption of the closed-form solution can be broken one at a time through
`MMConfig` (predictive drift signal, price jumps, adverse selection, latency, mis-specified
fill decay), which is what the experiments in this repository do.

All N trajectories run in lock-step (fixed horizon), so the environment is exposed directly
as a Stable-Baselines3 VecEnv with no Python loop over environments.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
import gymnasium as gym
from stable_baselines3.common.vec_env import VecEnv


@dataclass
class MMConfig:
    # Horizon and grid
    terminal_time: float = 1.0
    n_steps: int = 200
    # Midprice
    s0: float = 100.0
    sigma: float = 2.0
    # Order flow and fills
    arrival_rate: float = 140.0  # lambda, per unit time, each side
    kappa: float = 1.5  # true fill decay used by the simulator
    max_depth: float = 4.0  # action upper bound (fill prob exp(-6) ~ 0.25%)
    # Objective
    phi: float = 0.01  # running inventory aversion
    alpha: float = 0.001  # terminal inventory aversion
    max_inventory: int = 20
    initial_inventory: int = 0
    # --- Misspecifications (all off by default = the closed-form model) ---
    # Predictive drift: dS = beta * X dt + ..., dX = -theta X dt + eta dW', X observed.
    signal_beta: float = 0.0
    signal_theta: float = 5.0
    signal_eta: float = 1.0
    # Compound Poisson jumps in the midprice: rate per unit time, jump std.
    jump_rate: float = 0.0
    jump_std: float = 0.0
    # Adverse selection: after a fill on the bid (ask), midprice moves down (up) by this amount.
    adverse_impact: float = 0.0
    # Action latency in steps (the depth applied now was chosen `latency` steps ago).
    latency: int = 0
    # Agent observes its pending (not yet live) quotes when latency > 0.
    obs_pending: bool = False
    # Domain randomisation: per-trajectory parameters drawn at each reset (for robust training).
    randomize: bool = False
    rand_kappa: tuple = (0.75, 2.0)
    rand_adverse: tuple = (0.0, 0.3)

    @property
    def dt(self) -> float:
        return self.terminal_time / self.n_steps

    def to_dict(self):
        return asdict(self)


class MarketMakingVecEnv(VecEnv):
    """N lock-step trajectories exposed as an SB3 VecEnv.

    Observation (all roughly in [-1, 1]): [q / Q, 2 t / T - 1, X / X_scale]
    (X is the drift signal; it is identically zero when signal_beta == 0 but kept so every
    experiment uses the same network input).
    Action: Box([-1, 1]^2) mapped linearly to depths in [0, max_depth] for (bid, ask).
    """

    def __init__(self, cfg: MMConfig, num_envs: int = 64, seed: Optional[int] = None):
        self.cfg = cfg
        self.obs_dim = 3 + (2 * cfg.latency if cfg.obs_pending else 0)
        obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(self.obs_dim,), dtype=np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        super().__init__(num_envs, obs_space, act_space)
        self.rng = np.random.default_rng(seed)
        self._actions = None
        # stationary std of the OU signal, used for scaling
        self.x_scale = cfg.signal_eta / np.sqrt(2 * cfg.signal_theta) if cfg.signal_theta > 0 else 1.0
        self._init_state()

    # ------------------------------------------------------------------ state
    def _init_state(self):
        n, c = self.num_envs, self.cfg
        self.step_idx = 0
        self.q = np.full(n, float(c.initial_inventory))
        self.cash = np.zeros(n)
        self.S = np.full(n, c.s0)
        # OU signal starts from its stationary distribution
        self.X = self.rng.normal(0.0, self.x_scale, n) if c.signal_beta != 0 else np.zeros(n)
        self.queue = [np.full((n, 2), np.nan) for _ in range(c.latency)]  # pending actions
        if c.randomize:
            self.kappa_v = self.rng.uniform(*c.rand_kappa, n)
            self.eps_v = self.rng.uniform(*c.rand_adverse, n)
        else:
            self.kappa_v = np.full(n, c.kappa)
            self.eps_v = np.full(n, c.adverse_impact)
        # episode accumulators
        self.ep_reward = np.zeros(n)
        self.ep_fills = np.zeros((n, 2))
        self.ep_abs_q = np.zeros(n)
        self.ep_depth = np.zeros((n, 2))

    @property
    def t(self) -> float:
        return self.step_idx * self.cfg.dt

    def _obs(self) -> np.ndarray:
        c = self.cfg
        cols = [
            self.q / c.max_inventory,
            np.full(self.num_envs, 2 * self.t / c.terminal_time - 1),
            self.X / self.x_scale,
        ]
        if c.obs_pending:
            for pend in self.queue:  # oldest first; no quote yet = max depth
                cols += list(self.depth_to_action(np.where(np.isnan(pend), c.max_depth, pend)).T)
        return np.stack(cols, axis=1).astype(np.float32)

    def state_dict(self):
        return {"q": self.q.copy(), "t": self.t, "S": self.S.copy(), "X": self.X.copy(), "cash": self.cash.copy()}

    def action_to_depth(self, a: np.ndarray) -> np.ndarray:
        a = np.clip(a, -1.0, 1.0)
        return (a + 1.0) * 0.5 * self.cfg.max_depth

    def depth_to_action(self, d: np.ndarray) -> np.ndarray:
        d = np.clip(d, 0.0, self.cfg.max_depth)
        return d / self.cfg.max_depth * 2.0 - 1.0

    # ------------------------------------------------------------- dynamics
    def step_depths(self, depths: np.ndarray):
        """Advance one step with explicit depths (bid, ask) of shape (N, 2)."""
        c, n, rng = self.cfg, self.num_envs, self.rng
        dt = c.dt
        depths = np.clip(depths, 0.0, c.max_depth)
        if c.latency > 0:
            self.queue.append(depths)
            applied = self.queue.pop(0)
            # before the first chosen action arrives, the agent has no quote in the book
            no_quote = np.isnan(applied)
            applied = np.where(no_quote, c.max_depth, applied)
        else:
            applied = depths
            no_quote = np.zeros_like(applied, dtype=bool)

        wealth_before = self.cash + self.q * self.S

        # market-order arrivals (Bernoulli approximation of Poisson, lambda*dt = 0.7 by default)
        arrivals = rng.random((n, 2)) < c.arrival_rate * dt
        fills = arrivals & (rng.random((n, 2)) < np.exp(-self.kappa_v[:, None] * applied)) & ~no_quote
        # inventory limits: cannot buy at +Q or sell at -Q
        fills[:, 0] &= self.q < c.max_inventory
        fills[:, 1] &= self.q > -c.max_inventory
        bid_fill, ask_fill = fills[:, 0], fills[:, 1]
        self.cash += np.where(ask_fill, self.S + applied[:, 1], 0.0) - np.where(bid_fill, self.S - applied[:, 0], 0.0)
        self.q += bid_fill.astype(float) - ask_fill.astype(float)

        # midprice update
        dS = c.sigma * np.sqrt(dt) * rng.standard_normal(n)
        if c.signal_beta != 0:
            dS += c.signal_beta * self.X * dt
            self.X += -c.signal_theta * self.X * dt + c.signal_eta * np.sqrt(dt) * rng.standard_normal(n)
        if c.jump_rate > 0:
            jumps = rng.random(n) < c.jump_rate * dt
            dS += np.where(jumps, rng.normal(0.0, c.jump_std, n), 0.0)
        if c.adverse_impact != 0 or c.randomize:
            dS += self.eps_v * (ask_fill.astype(float) - bid_fill.astype(float))
        self.S += dS
        self.step_idx += 1

        wealth_after = self.cash + self.q * self.S
        reward = (wealth_after - wealth_before) - c.phi * self.q**2 * dt
        done = self.step_idx >= c.n_steps
        if done:
            reward = reward - c.alpha * self.q**2

        self.ep_reward += reward
        self.ep_fills += fills
        self.ep_abs_q += np.abs(self.q)
        self.ep_depth += applied
        return reward, done

    def episode_summary(self):
        c = self.cfg
        return {
            "objective": self.ep_reward.copy(),
            "pnl": self.cash + self.q * self.S,
            "terminal_q": self.q.copy(),
            "fills_bid": self.ep_fills[:, 0].copy(),
            "fills_ask": self.ep_fills[:, 1].copy(),
            "mean_abs_q": self.ep_abs_q / c.n_steps,
            "mean_depth_bid": self.ep_depth[:, 0] / c.n_steps,
            "mean_depth_ask": self.ep_depth[:, 1] / c.n_steps,
        }

    # ------------------------------------------------------------ VecEnv API
    def reset(self):
        self._init_state()
        return self._obs()

    def step_async(self, actions):
        self._actions = np.asarray(actions, dtype=np.float64).reshape(self.num_envs, 2)

    def step_wait(self):
        reward, done = self.step_depths(self.action_to_depth(self._actions))
        dones = np.full(self.num_envs, done)
        if done:
            term_obs = self._obs()
            summ = self.episode_summary()
            infos = [
                {
                    "terminal_observation": term_obs[i],
                    "episode": {"r": float(summ["objective"][i]), "l": self.cfg.n_steps},
                    "pnl": float(summ["pnl"][i]),
                }
                for i in range(self.num_envs)
            ]
            obs = self.reset()
        else:
            infos = [{} for _ in range(self.num_envs)]
            obs = self._obs()
        return obs, reward.astype(np.float32), dones, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * len(self._idx(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self, method_name)(*args, **kwargs)] * len(self._idx(indices))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._idx(indices))

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs

    def _idx(self, indices):
        if indices is None:
            return range(self.num_envs)
        if isinstance(indices, int):
            return [indices]
        return indices
