"""Exact discrete-time dynamic-programming optimum for the simulator.

Solves the Bellman equation of `MarketMakingVecEnv` on its own time grid (Bernoulli arrivals,
exponential fills, inventory limits, running and terminal penalties) with state (t, q, Y), where
Y is the drift signal (a single grid point when there is no signal). Covers the reference model,
the alpha signal, adverse selection, jumps (mean zero, so they drop out of the expectation) and
any fill decay. Latency is not covered (it would need the pending actions in the state).

Given the continuation value C, the expected one-step value for depths (db, da) is

    C0 + pb (db + Cb - C0) + pa (da + Ca - C0) + pb pa K,      K = 2 C0 - Cb - Ca,

with pb = lam dt e^{-kappa db}, pa likewise, Cb (Ca) the value after a bid (ask) fill
(including the adverse price move), and K independent of the depths. For fixed db the optimal
da is analytic: maximise e^{-kappa da}(da + c) => da = max(0, 1/kappa - c). We grid db finely
and take da analytically, so the result is exact up to the db grid (0.005).
"""
from __future__ import annotations

import numpy as np

from .env import MMConfig


class DPPolicy:
    def __init__(self, cfg: MMConfig, n_y: int = 81, y_width: float = 4.0, db_step: float = 0.005, n_gh: int = 9):
        self.cfg = cfg
        c = cfg
        dt, lam, k, eps = c.dt, c.arrival_rate, c.kappa, c.adverse_impact
        Q = c.max_inventory
        self.qs = np.arange(-Q, Q + 1).astype(float)  # index j <-> q = j - Q
        has_signal = c.signal_beta != 0
        sd = c.signal_eta / np.sqrt(2 * c.signal_theta) if has_signal else 1.0
        self.ys = np.linspace(-y_width * sd, y_width * sd, n_y) if has_signal else np.zeros(1)
        nq, ny = len(self.qs), len(self.ys)
        gh_x, gh_w = np.polynomial.hermite_e.hermegauss(n_gh)
        gh_w = gh_w / gh_w.sum()
        dbs = np.arange(0.0, c.max_depth + 1e-9, db_step)
        p_db = lam * dt * np.exp(-k * dbs)  # (nd,)

        q = self.qs[:, None]  # (nq, 1)
        y = self.ys[None, :]  # (1, ny)
        drift = c.signal_beta * y * dt  # expected dS from the signal
        self.bid = np.zeros((c.n_steps, nq, ny))
        self.ask = np.zeros((c.n_steps, nq, ny))
        V = np.broadcast_to(-c.alpha * q**2, (nq, ny)).copy()  # value after the last step's penalty
        for n in range(c.n_steps - 1, -1, -1):
            last = n == c.n_steps - 1
            # E_Y'[V_{n+1}(q', Y')] for every q' and current Y
            if has_signal:
                y_next = y - c.signal_theta * y * dt + c.signal_eta * np.sqrt(dt) * gh_x[:, None, None]  # (gh,1,ny)
                EV = np.zeros((nq, ny))
                for g in range(n_gh):
                    yn = np.clip(y_next[g, 0], self.ys[0], self.ys[-1])
                    EV += gh_w[g] * np.stack([np.interp(yn, self.ys, V[j]) for j in range(nq)])
            else:
                EV = V
            # continuation for landing at q' with price move mean m: q' * m - phi q'^2 dt + EV(q')
            def cont(shift, adverse):
                qn_idx = np.clip(np.arange(nq) + shift, 0, nq - 1)
                qn = self.qs[qn_idx][:, None]
                val = qn * (drift + adverse) - c.phi * qn**2 * dt + EV[qn_idx]
                return val

            C0 = cont(0, 0.0)
            Cb = cont(+1, -eps)  # bought: price moves down by eps
            Ca = cont(-1, +eps)  # sold: price moves up by eps
            K = 2 * C0 - Cb - Ca
            can_buy = (self.qs < Q)[:, None]
            can_sell = (self.qs > -Q)[:, None]
            # grid over db (nd, nq, ny); analytic da
            pb = p_db[:, None, None] * can_buy[None]
            cA = (Ca - C0)[None] + pb * K[None]
            da = np.clip(1.0 / k - cA, 0.0, c.max_depth)
            pa = lam * dt * np.exp(-k * da) * can_sell[None]
            val = C0[None] + pb * (dbs[:, None, None] + (Cb - C0)[None]) + pa * (da + (Ca - C0)[None]) + pb * pa * K[None]
            best = np.argmax(val, axis=0)
            self.bid[n] = np.where(can_buy, dbs[best], c.max_depth)
            self.ask[n] = np.where(can_sell, np.take_along_axis(da, best[None], 0)[0], c.max_depth)
            V = np.take_along_axis(val, best[None], 0)[0]
        self.value0 = V  # (nq, ny) at t = 0

    def value(self, q0: int = 0) -> float:
        """Exact expected objective from q0 (averaged over the stationary signal if present)."""
        j = q0 + self.cfg.max_inventory
        if len(self.ys) == 1:
            return float(self.value0[j, 0])
        sd = self.cfg.signal_eta / np.sqrt(2 * self.cfg.signal_theta)
        w = np.exp(-0.5 * (self.ys / sd) ** 2)
        return float(np.sum(w * self.value0[j]) / w.sum())

    def __call__(self, env) -> np.ndarray:
        n = min(env.step_idx, self.cfg.n_steps - 1)
        j = (np.clip(env.q, -self.cfg.max_inventory, self.cfg.max_inventory) + self.cfg.max_inventory).astype(int)
        if len(self.ys) == 1:
            return np.stack([self.bid[n, j, 0], self.ask[n, j, 0]], axis=1)
        y = np.clip(env.X, self.ys[0], self.ys[-1])
        pos = np.interp(y, self.ys, np.arange(len(self.ys)))
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, len(self.ys) - 1)
        w = pos - lo
        bid = (1 - w) * self.bid[n, j, lo] + w * self.bid[n, j, hi]
        ask = (1 - w) * self.ask[n, j, lo] + w * self.ask[n, j, hi]
        return np.stack([bid, ask], axis=1)


def evaluate_policy(cfg, depth_fn, n_y=81, y_width=4.0, n_gh=9):
    """Exact expected objective (no Monte Carlo) of a Markov depth policy in the discrete simulator,
    from q = 0 (averaged over the stationary signal). `depth_fn(n, qs, ys)` returns bid and ask
    depth arrays of shape (len(qs), len(ys)). Same recursion as DPPolicy with the max replaced by
    the given depths."""
    c = cfg; dt, lam, k, eps = c.dt, c.arrival_rate, c.kappa, c.adverse_impact
    Q = c.max_inventory; qs = np.arange(-Q, Q + 1).astype(float)
    has_signal = c.signal_beta != 0
    sd = c.signal_eta / np.sqrt(2 * c.signal_theta) if has_signal else 1.0
    ys = np.linspace(-y_width * sd, y_width * sd, n_y) if has_signal else np.zeros(1)
    nq, ny = len(qs), len(ys)
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(n_gh); gh_w = gh_w / gh_w.sum()
    q = qs[:, None]; y = ys[None, :]; drift = c.signal_beta * y * dt
    V = np.broadcast_to(-c.alpha * q**2, (nq, ny)).copy()
    for n in range(c.n_steps - 1, -1, -1):
        if has_signal:
            y_next = y - c.signal_theta * y * dt + c.signal_eta * np.sqrt(dt) * gh_x[:, None, None]
            EV = np.zeros((nq, ny))
            for g in range(n_gh):
                yn = np.clip(y_next[g, 0], ys[0], ys[-1])
                EV += gh_w[g] * np.stack([np.interp(yn, ys, V[j]) for j in range(nq)])
        else:
            EV = V
        def cont(shift, adverse):
            idx = np.clip(np.arange(nq) + shift, 0, nq - 1); qn = qs[idx][:, None]
            return qn * (drift + adverse) - c.phi * qn**2 * dt + EV[idx]
        C0, Cb, Ca = cont(0, 0.0), cont(1, -eps), cont(-1, eps)
        K = 2 * C0 - Cb - Ca
        db, da = depth_fn(n, qs, ys)  # (nq, ny) each
        db = np.clip(db, 0, c.max_depth); da = np.clip(da, 0, c.max_depth)
        pb = lam * dt * np.exp(-k * db) * (qs < Q)[:, None]
        pa = lam * dt * np.exp(-k * da) * (qs > -Q)[:, None]
        V = C0 + pb * (db + Cb - C0) + pa * (da + Ca - C0) + pb * pa * K
    j = Q
    if ny == 1: return float(V[j, 0])
    w = np.exp(-0.5 * (ys / sd) ** 2); return float(np.sum(w * V[j]) / w.sum())

