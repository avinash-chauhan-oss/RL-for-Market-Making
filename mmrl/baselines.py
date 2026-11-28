"""Closed-form and heuristic market-making policies.

Each policy is a callable `policy(env) -> depths` with depths of shape (N, 2) = (bid, ask),
reading the true state from `env.state_dict()`.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from .env import MMConfig


class CarteaJaimungalPolicy:
    """Optimal policy for the CJ running-penalty criterion (Cartea, Jaimungal & Penalva 2015,
    Sec. 10.2, eq. 10.11), mirroring mbt_gym's CarteaJaimungalMmAgent.

    `kappa` and `arrival_rate` are the *model's* parameters, which may differ from the
    simulator's when we study mis-calibration.
    """

    def __init__(self, cfg: MMConfig, kappa: float | None = None, arrival_rate: float | None = None):
        self.cfg = cfg
        self.kappa = cfg.kappa if kappa is None else kappa
        lam = cfg.arrival_rate if arrival_rate is None else arrival_rate
        Q = cfg.max_inventory
        qs = np.arange(Q, -Q - 1, -1)  # index i <-> inventory Q - i
        m = len(qs)
        A = np.zeros((m, m))
        for i, q in enumerate(qs):
            A[i, i] = -cfg.phi * self.kappa * q**2
            if i + 1 < m:
                A[i, i + 1] = lam * np.exp(-1.0)
            if i > 0:
                A[i, i - 1] = lam * np.exp(-1.0)
        z = np.exp(-cfg.alpha * self.kappa * qs**2)
        # precompute h(t, q) on the time grid
        self.h = np.zeros((cfg.n_steps + 1, m))
        for k in range(cfg.n_steps + 1):
            tau = cfg.terminal_time - k * cfg.dt
            omega = expm(A * tau) @ z
            self.h[k] = np.log(omega) / self.kappa
        self.Q = Q

    def depths_at(self, q: np.ndarray, k: int) -> np.ndarray:
        Q = self.Q
        k = min(k, self.cfg.n_steps)
        idx = (Q - np.clip(q, -Q, Q)).astype(int)  # index of inventory q
        h = self.h[k]
        h0 = h[idx]
        h_up = h[np.clip(idx - 1, 0, 2 * Q)]  # q + 1
        h_dn = h[np.clip(idx + 1, 0, 2 * Q)]  # q - 1
        bid = 1.0 / self.kappa + h0 - h_up
        ask = 1.0 / self.kappa + h0 - h_dn
        bid = np.where(q >= Q, self.cfg.max_depth, bid)
        ask = np.where(q <= -Q, self.cfg.max_depth, ask)
        return np.stack([bid, ask], axis=1)

    def __call__(self, env) -> np.ndarray:
        return self.depths_at(env.q, env.step_idx)


class SignalSkewCJPolicy:
    """Hand-crafted extension of CJ for the drift-signal setting: shift both quotes by the
    expected price move over the remaining horizon, E[S_T - S_t | X_t] = beta X (1 - e^{-theta tau}) / theta.
    Not optimal, but a natural practitioner baseline."""

    def __init__(self, cfg: MMConfig, **cj_kwargs):
        self.cfg, self.cj = cfg, CarteaJaimungalPolicy(cfg, **cj_kwargs)

    def __call__(self, env) -> np.ndarray:
        c = self.cfg
        tau = c.terminal_time - env.t
        skew = c.signal_beta * env.X * (1 - np.exp(-c.signal_theta * tau)) / c.signal_theta
        d = self.cj(env)
        return np.stack([d[:, 0] - skew, d[:, 1] + skew], axis=1)


class ImpactAwareCJPolicy:
    """CJ depths widened by the known per-fill adverse impact (first-order correction)."""

    def __init__(self, cfg: MMConfig, **cj_kwargs):
        self.cfg, self.cj = cfg, CarteaJaimungalPolicy(cfg, **cj_kwargs)

    def __call__(self, env) -> np.ndarray:
        return self.cj(env) + self.cfg.adverse_impact


class AvellanedaStoikovPolicy:
    """Avellaneda & Stoikov (2008) exponential-utility approximation with risk aversion gamma."""

    def __init__(self, cfg: MMConfig, gamma: float = 0.1, kappa: float | None = None):
        self.cfg, self.gamma = cfg, gamma
        self.kappa = cfg.kappa if kappa is None else kappa

    def __call__(self, env) -> np.ndarray:
        c, g, k = self.cfg, self.gamma, self.kappa
        tau = c.terminal_time - env.t
        shift = env.q * g * c.sigma**2 * tau  # reservation price = S - shift
        half = 0.5 * (g * c.sigma**2 * tau + 2.0 / g * np.log(1.0 + g / k))
        bid = half + shift
        ask = half - shift
        return np.stack([bid, ask], axis=1)


class FixedSpreadPolicy:
    """Symmetric constant depth (the risk-neutral optimum is 1/kappa)."""

    def __init__(self, cfg: MMConfig, depth: float | None = None):
        self.depth = 1.0 / cfg.kappa if depth is None else depth

    def __call__(self, env) -> np.ndarray:
        return np.full((env.num_envs, 2), self.depth)


class SB3Policy:
    """Wraps a trained Stable-Baselines3 model as a depth policy."""

    def __init__(self, model):
        self.model = model

    def __call__(self, env) -> np.ndarray:
        a, _ = self.model.predict(env._obs(), deterministic=True)
        return env.action_to_depth(a)
