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


def _cj_generator(cfg: MMConfig, kappa: float, lam: float, impact: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Generator matrix of the linearised CJ HJB, omega' = -A omega, on inventories
    qs = Q, Q-1, ..., -Q (index i <-> q = Q - i), with a known per-fill price impact `impact`.

    With impact eps a bid fill changes marked-to-market wealth by delta_b - (q+1) eps and an
    ask fill by delta_a + (q-1) eps, so the off-diagonal weights become
    lam e^{-1} e^{-kappa (q+1) eps} (q -> q+1) and lam e^{-1} e^{kappa (q-1) eps} (q -> q-1);
    eps = 0 gives the CJ matrix of Cartea, Jaimungal & Penalva (2015, Sec. 10.2).
    """
    Q = cfg.max_inventory
    qs = np.arange(Q, -Q - 1, -1)
    m = len(qs)
    A = np.zeros((m, m))
    for i, q in enumerate(qs):
        A[i, i] = -cfg.phi * kappa * q**2
        if i > 0:  # neighbour i-1 is inventory q+1 (a bid fill)
            A[i, i - 1] = lam * np.exp(-1.0) * np.exp(-kappa * (q + 1) * impact)
        if i + 1 < m:  # neighbour i+1 is inventory q-1 (an ask fill)
            A[i, i + 1] = lam * np.exp(-1.0) * np.exp(kappa * (q - 1) * impact)
    return A, qs


class ImpactCJPolicy:
    """Closed-form optimum of the CJ criterion when every fill moves the midprice against the
    maker by a known amount eps (our adverse-selection setting). The value function is still
    W + kappa^{-1} log omega(t, q) with omega = e^{A (T-t)} z, and the optimal depths are

        delta_b = 1/kappa + h(q) - h(q+1) + (q+1) eps,   delta_a = 1/kappa + h(q) - h(q-1) - (q-1) eps,

    clipped at zero. This is the model-based correction a practitioner who knows eps would use.
    """

    def __init__(self, cfg: MMConfig, impact: float | None = None, kappa: float | None = None, arrival_rate: float | None = None):
        self.cfg = cfg
        self.eps = cfg.adverse_impact if impact is None else impact
        self.kappa = cfg.kappa if kappa is None else kappa
        lam = cfg.arrival_rate if arrival_rate is None else arrival_rate
        A, qs = _cj_generator(cfg, self.kappa, lam, self.eps)
        z = np.exp(-cfg.alpha * self.kappa * qs**2)
        self.h = np.zeros((cfg.n_steps + 1, len(qs)))
        for k in range(cfg.n_steps + 1):
            tau = cfg.terminal_time - k * cfg.dt
            self.h[k] = np.log(expm(A * tau) @ z) / self.kappa
        self.Q = cfg.max_inventory

    def __call__(self, env) -> np.ndarray:
        Q, eps = self.Q, self.eps
        k = min(env.step_idx, self.cfg.n_steps)
        q = np.clip(env.q, -Q, Q)
        idx = (Q - q).astype(int)
        h = self.h[k]
        bid = 1.0 / self.kappa + h[idx] - h[np.clip(idx - 1, 0, 2 * Q)] + (q + 1) * eps
        ask = 1.0 / self.kappa + h[idx] - h[np.clip(idx + 1, 0, 2 * Q)] - (q - 1) * eps
        bid = np.where(q >= Q, self.cfg.max_depth, bid)
        ask = np.where(q <= -Q, self.cfg.max_depth, ask)
        return np.clip(np.stack([bid, ask], axis=1), 0.0, self.cfg.max_depth)


class AlphaCJPolicy:
    """First-order asymptotic solution of the CJ problem with an observed alpha signal, in the
    spirit of Cartea, Jaimungal & Ricci (2014) and Cartea, Jaimungal & Penalva (2015, Ch. 10).

    The midprice drift is beta Y_t with dY = -theta Y dt + eta dB. Writing the value function as
    W + h0(t, q) + Y g(t, q) + O(Y^2), with h0 the CJ solution, and differentiating the HJB in Y
    at Y = 0 gives a linear system of ODEs for g (terminal condition g(T, q) = 0):

        d_t g + beta q - theta g + lam e^{-1} [ r+ (g(q+1) - g(q)) + r- (g(q-1) - g(q)) ] = 0,

    with r+- = exp(kappa (h0(q+-1) - h0(q))) (terms dropped at the inventory limits). The
    depths are the CJ depths corrected to first order in Y:

        delta_b = delta_b^CJ - Y (g(q+1) - g(q)),     delta_a = delta_a^CJ - Y (g(q-1) - g(q)).

    Without inventory aversion (phi = alpha = 0, no limits) g = beta q (1 - e^{-theta tau}) / theta
    and the correction reduces to shifting both quotes by the expected remaining drift, i.e.
    to `SignalSkewCJPolicy`; with phi > 0 the shift is smaller and depends on inventory.
    """

    def __init__(self, cfg: MMConfig, kappa: float | None = None, arrival_rate: float | None = None, substeps: int = 10):
        self.cfg = c = cfg
        self.kappa = c.kappa if kappa is None else kappa
        lam = c.arrival_rate if arrival_rate is None else arrival_rate
        self.cj = CarteaJaimungalPolicy(cfg, kappa=self.kappa, arrival_rate=lam)
        A, qs = _cj_generator(c, self.kappa, lam)
        z = np.exp(-c.alpha * self.kappa * qs**2)
        m = len(qs)
        # Backward integration of the linear system dg/dtau = M(tau) g + beta q (tau = T - t) on a
        # fine grid with an exponential integrator (M frozen at each sub-step midpoint), which is
        # stable for the stiff systems that large inventory aversion produces.
        n_fine = c.n_steps * substeps
        dtf = c.terminal_time / n_fine
        E_half = expm(A * dtf / 2)
        b = c.signal_beta * qs.astype(float)
        aug = np.zeros((m + 1, m + 1))
        g = np.zeros(m)
        om = z.copy()
        self.g = np.zeros((c.n_steps + 1, m))
        for j in range(n_fine):  # j-th fine step backwards from T
            om_mid = E_half @ om
            r_up = np.zeros(m)  # weight on g(q+1) (index i-1)
            r_dn = np.zeros(m)  # weight on g(q-1) (index i+1)
            r_up[1:] = om_mid[:-1] / om_mid[1:]
            r_dn[:-1] = om_mid[1:] / om_mid[:-1]
            M = lam * np.exp(-1.0) * (np.diag(r_up[1:], -1) + np.diag(r_dn[:-1], 1) - np.diag(r_up + r_dn))
            M -= c.signal_theta * np.eye(m)
            aug[:m, :m], aug[:m, m] = M * dtf, b * dtf
            g = (expm(aug) @ np.append(g, 1.0))[:m]
            om = E_half @ om_mid
            if (j + 1) % substeps == 0:
                self.g[c.n_steps - (j + 1) // substeps] = g
        self.Q = c.max_inventory

    def __call__(self, env) -> np.ndarray:
        Q = self.Q
        k = min(env.step_idx, self.cfg.n_steps)
        q = np.clip(env.q, -Q, Q)
        idx = (Q - q).astype(int)
        g = self.g[k]
        d = self.cj.depths_at(env.q, env.step_idx)
        bid = d[:, 0] - env.X * (g[np.clip(idx - 1, 0, 2 * Q)] - g[idx])
        ask = d[:, 1] - env.X * (g[np.clip(idx + 1, 0, 2 * Q)] - g[idx])
        bid = np.where(q >= Q, self.cfg.max_depth, bid)
        ask = np.where(q <= -Q, self.cfg.max_depth, ask)
        return np.clip(np.stack([bid, ask], axis=1), 0.0, self.cfg.max_depth)
