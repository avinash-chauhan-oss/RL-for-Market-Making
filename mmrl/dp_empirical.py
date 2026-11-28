"""Dynamic-programming market maker with an *empirical* fill curve and depth-dependent markout.

A practitioner's model-based baseline for the replay study. On training days we measure, for each
depth delta on a grid,
    p(delta)  : probability per step that a quote at depth delta is filled (trade-through rule),
    m(delta)  : mean mid-price move against the quote over the following `h` steps, given a fill
                (signed so that negative = adverse for the quoting side; for an ask fill
                the mid move is -m(delta)),
separately for bid and ask. The DP then optimises the CJ criterion assuming fills arrive
independently with these probabilities and that a fill moves the mid by m(delta) (applied to the
whole post-fill inventory), plus an optional maker rebate per fill. No signal is used.
"""
from __future__ import annotations

import numpy as np


def measure_fill_markout(data: dict, depths: np.ndarray, h: int = 10, tick: float = 0.001, rule: str = "through"):
    mid = data["mid"]
    same = np.roll(data["day_id"], -h) == data["day_id"]
    lo, hi = np.roll(data["min_sell"], -1), np.roll(data["max_buy"], -1)
    fut = np.roll(mid, -h) - mid
    pb, pa, mb, ma = [], [], [], []
    for d in depths:
        bp = np.floor((mid - d) / tick + 1e-9) * tick
        ap = np.ceil((mid + d) / tick - 1e-9) * tick
        if rule == "through":
            fb, fa = lo < bp - 1e-9, hi > ap + 1e-9
        else:
            fb, fa = lo <= bp + 1e-9, hi >= ap - 1e-9
        fb &= same
        fa &= same
        pb.append(fb.mean()); pa.append(fa.mean())
        # bid fill: price move after the fill (negative = adverse); ask fill: sign flipped
        mb.append(fut[fb].mean() if fb.any() else 0.0)
        ma.append(-fut[fa].mean() if fa.any() else 0.0)
    return np.array(pb), np.array(pa), np.array(mb), np.array(ma)


class EmpiricalDPPolicy:
    def __init__(self, n_steps: int, phi: float, alpha: float, max_inventory: int, depths: np.ndarray,
                 pb, pa, mb, ma, rebate: float = 0.0):
        """rebate: payment per fill in price units (positive = rebate received)."""
        self.n_steps, self.Q, self.depths = n_steps, max_inventory, depths
        Q = max_inventory
        qs = np.arange(-Q, Q + 1).astype(float)
        nq = len(qs)
        D = len(depths)
        self.bid_i = np.zeros((n_steps, nq), int)
        self.ask_i = np.zeros((n_steps, nq), int)
        V = -alpha * qs**2
        can_buy, can_sell = qs < Q, qs > -Q
        for n in range(n_steps - 1, -1, -1):
            def cont(shift):
                idx = np.clip(np.arange(nq) + shift, 0, nq - 1)
                return qs[idx], V[idx]
            q0, V0 = cont(0)
            qb, Vb = cont(1)
            qa, Va = cont(-1)
            C0 = -phi * q0**2 + V0  # (nq,)
            # value of each outcome for each depth choice: (nq, D)
            gb = depths[None] + rebate + qb[:, None] * mb[None] - phi * qb[:, None] ** 2 + Vb[:, None]
            ga = depths[None] + rebate - qa[:, None] * ma[None] - phi * qa[:, None] ** 2 + Va[:, None]
            # both fill: inventory unchanged, both spreads earned, both moves applied to q
            gab = (depths[:, None] + depths[None, :])[None] + 2 * rebate + q0[:, None, None] * (mb[None, :, None] - ma[None, None, :]) + C0[:, None, None]
            PB = pb[None, :, None] * can_buy[:, None, None]
            PA = pa[None, None, :] * can_sell[:, None, None]
            val = ((1 - PB) * (1 - PA) * C0[:, None, None] + PB * (1 - PA) * gb[:, :, None]
                   + (1 - PB) * PA * ga[:, None, :] + PB * PA * gab)
            flat = val.reshape(nq, -1)
            best = flat.argmax(1)
            self.bid_i[n], self.ask_i[n] = np.unravel_index(best, (D, D))
            V = flat[np.arange(nq), best]
        self.value0 = V

    def __call__(self, env) -> np.ndarray:
        n = min(env.step_idx, self.n_steps - 1)
        j = (np.clip(env.q, -self.Q, self.Q) + self.Q).astype(int)
        return np.stack([self.depths[self.bid_i[n, j]], self.depths[self.ask_i[n, j]]], axis=1)
