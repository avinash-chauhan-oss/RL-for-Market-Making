"""Historical replay of Binance BTCUSDT 1-second bars with a trade-through fill rule.

Units: one inventory unit is 0.01 BTC and prices are in dollars per unit (= USD price / 100), so a
depth of 0.10 is $10 per BTC away from the mid. One step is one second.

At step t the agent sees the state at the end of second t and posts depths (db, da) around mid_t.
During second t+1 the bid is filled if a seller-initiated trade prints strictly below the bid
price (min_sell_px_{t+1} < mid_t - db), and the ask if a buyer-initiated trade prints strictly
above the ask price. Requiring a trade *through* the quote means the fill does not depend on queue
position, which is the conservative convention in backtests of passive strategies. Our orders do
not affect prices (no market impact), a standard and acknowledged limitation of replay tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import gymnasium as gym
from stable_baselines3.common.vec_env import VecEnv

ROOT = Path(__file__).resolve().parents[1]
SCALE = 100.0  # USD per BTC -> USD per 0.01 BTC


@dataclass
class ReplayConfig:
    n_steps: int = 300  # 5-minute episodes
    phi: float = 1e-4  # running inventory aversion per second (price units^2 / s)
    alpha: float = 1e-3
    max_inventory: int = 20
    max_depth: float = 0.5  # $50 per BTC
    maker_fee: float = 0.0  # fraction of notional per fill (negative = rebate)
    signal_halflife: float = 3.0
    # "through": fill only if a trade prints strictly through our price (pessimistic, queue-independent)
    # "at": fill if a trade prints at or through our price (optimistic: front of the queue)
    fill_rule: str = "through"
    tick: float = 0.001  # $0.10 per BTC in price units
    # "basic": [q, t, signal]; "rich" adds standardised short-horizon volatility, trade intensity and spread
    features: str = "basic"

    @property
    def dt(self):
        return 1.0


def load_days(days: Sequence[str], bars: str = "bars") -> dict:
    """Concatenate days; returns arrays plus `valid_start` indices (episodes never cross days)."""
    frames = [pd.read_parquet(ROOT / "data" / bars / f"{d}.parquet") for d in days]
    out = {k: [] for k in ["mid", "min_sell", "max_buy", "imb", "ofi", "day_id", "spread", "ntrades"]}
    for i, df in enumerate(frames):
        mid = df["mid"].to_numpy() / SCALE
        out["mid"].append(mid)
        out["min_sell"].append(df["min_sell_px"].fillna(np.inf).to_numpy() / SCALE)
        out["max_buy"].append(df["max_buy_px"].fillna(-np.inf).to_numpy() / SCALE)
        bq, aq = df["bid_qty"].to_numpy(), df["ask_qty"].to_numpy()
        out["imb"].append((bq - aq) / np.maximum(bq + aq, 1e-9))
        out["ofi"].append(df["ofi"].to_numpy())
        out["day_id"].append(np.full(len(df), i))
        out["spread"].append(df["spread"].to_numpy() / SCALE)
        out["ntrades"].append((df["n_buy"] + df["n_sell"]).to_numpy().astype(float))
    return {k: np.concatenate(v) for k, v in out.items()}


def mirror(data: dict) -> dict:
    """Training-set augmentation: append a price-reflected copy of every day (rally <-> sell-off,
    buyer <-> seller), so that a policy cannot profit in training from the sample's net drift.
    Reflection is about a constant on the tick grid, so spreads, depths and fills are preserved."""
    c = np.ceil(2 * data["mid"].max())  # reflected prices stay positive and on the grid
    m = {"mid": c - data["mid"], "min_sell": c - data["max_buy"], "max_buy": c - data["min_sell"],
         "imb": -data["imb"], "ofi": -data["ofi"], "day_id": data["day_id"] + data["day_id"].max() + 1,
         "spread": data["spread"], "ntrades": data["ntrades"]}
    return {k: np.concatenate([data[k], m[k]]) for k in data}


def signal_features(data: dict, halflife: float = 3.0):
    """Raw predictive features: L1 queue imbalance and an EWMA of order-flow imbalance."""
    ofi = pd.Series(data["ofi"]).ewm(halflife=halflife).mean().to_numpy()
    return np.stack([data["imb"], ofi], axis=1)


class LinearSignal:
    """Expected next-second mid change from features, fitted by OLS on training days.
    `y` is the prediction in price units per second; `scale` its standard deviation."""

    def fit(self, data: dict, halflife: float = 3.0, horizon: int = 1):
        X = signal_features(data, halflife)
        fut = np.roll(data["mid"], -horizon) - data["mid"]
        same_day = np.roll(data["day_id"], -horizon) == data["day_id"]
        Xc = np.column_stack([X, np.ones(len(X))])[same_day]
        self.coef, *_ = np.linalg.lstsq(Xc, fut[same_day] / horizon, rcond=None)
        y = self.predict(data)
        self.scale = float(np.std(y))
        resid = fut[same_day] / horizon - y[same_day]
        self.r2 = float(1 - resid.var() / (fut[same_day] / horizon).var())
        self.halflife = halflife
        return self

    def predict(self, data: dict) -> np.ndarray:
        X = signal_features(data, getattr(self, "halflife", 3.0))
        return X @ self.coef[:2] + self.coef[2]


def context_features(data: dict, halflife: float = 20.0) -> np.ndarray:
    """Volatility (EWMA |d mid|), trade intensity (EWMA trade count) and spread, log-transformed.
    Causal: row t uses information up to the end of step t only."""
    dm = np.abs(np.diff(data["mid"], prepend=data["mid"][0]))
    vol = pd.Series(dm).ewm(halflife=halflife).mean().to_numpy()
    inten = pd.Series(data["ntrades"]).ewm(halflife=halflife).mean().to_numpy()
    return np.stack([np.log(vol + 1e-4), np.log(inten + 0.1), np.log(data["spread"] + 1e-4)], axis=1)


class ReplayVecEnv(VecEnv):
    """N episodes replayed in lock-step from random start times. Same interface as
    MarketMakingVecEnv: observation [q/Q, 2t/T-1, y/sd(y)], where y is the fitted signal."""

    def __init__(self, cfg: ReplayConfig, data: dict, signal: LinearSignal, num_envs: int = 64,
                 seed: int | None = None, starts: np.ndarray | None = None):
        self.cfg, self.data = cfg, data
        self.ctx = None
        if cfg.features == "rich":
            ctx = context_features(data)
            mu, sd = getattr(signal, "ctx_mu", None), getattr(signal, "ctx_sd", None)
            if mu is None:  # standardise with training-day statistics, stored on the fitted signal
                signal.ctx_mu, signal.ctx_sd = mu, sd = ctx.mean(0), ctx.std(0)
            self.ctx = ((ctx - mu) / sd).astype(np.float32)
        obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(3 if self.ctx is None else 6,), dtype=np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        super().__init__(num_envs, obs_space, act_space)
        self.rng = np.random.default_rng(seed)
        self.y = signal.predict(data)
        self.y_scale = signal.scale
        day = data["day_id"]
        ok = np.ones(len(day), bool)
        ok[-cfg.n_steps - 1:] = False
        ok &= np.roll(day, -(cfg.n_steps + 1)) == day
        self.valid = np.flatnonzero(ok)
        self.fixed_starts = starts
        self.max_depth = cfg.max_depth
        self._init_state()

    def _init_state(self):
        n = self.num_envs
        self.start = self.fixed_starts if self.fixed_starts is not None else self.rng.choice(self.valid, n)
        self.step_idx = 0
        self.q = np.zeros(n)
        self.cash = np.zeros(n)
        self.ep_reward = np.zeros(n)
        self.ep_fills = np.zeros((n, 2))
        self.ep_abs_q = np.zeros(n)
        self.ep_depth = np.zeros((n, 2))
        self.ep_fees = np.zeros(n)

    @property
    def idx(self):
        return self.start + self.step_idx

    @property
    def S(self):
        return self.data["mid"][self.idx]

    @property
    def X(self):  # signal in price units per second (same role as the OU factor in the simulator)
        return self.y[self.idx]

    @property
    def t(self):
        return float(self.step_idx)

    def _obs(self):
        c = self.cfg
        o = np.stack([self.q / c.max_inventory, np.full(self.num_envs, 2 * self.step_idx / c.n_steps - 1),
                      self.X / self.y_scale], axis=1).astype(np.float32)
        return o if self.ctx is None else np.concatenate([o, self.ctx[self.idx]], axis=1)

    def action_to_depth(self, a):
        return (np.clip(a, -1, 1) + 1) * 0.5 * self.cfg.max_depth

    def step_depths(self, depths):
        c, d = self.cfg, np.clip(depths, 0.0, self.cfg.max_depth)
        i = self.idx
        mid0, mid1 = self.data["mid"][i], self.data["mid"][i + 1]
        # quotes sit on the tick grid, never inside the current best bid/ask is not enforced (mid +/- depth)
        bid_px = np.floor((mid0 - d[:, 0]) / c.tick + 1e-9) * c.tick
        ask_px = np.ceil((mid0 + d[:, 1]) / c.tick - 1e-9) * c.tick
        lo, hi = self.data["min_sell"][i + 1], self.data["max_buy"][i + 1]
        if c.fill_rule == "through":
            bid_hit, ask_hit = lo < bid_px - 1e-9, hi > ask_px + 1e-9
        else:
            bid_hit, ask_hit = lo <= bid_px + 1e-9, hi >= ask_px - 1e-9
        bid_fill = bid_hit & (self.q < c.max_inventory)
        ask_fill = ask_hit & (self.q > -c.max_inventory)
        fee = c.maker_fee * (bid_fill * bid_px + ask_fill * ask_px)
        w0 = self.cash + self.q * mid0
        self.cash += ask_fill * ask_px - bid_fill * bid_px - fee
        self.q += bid_fill.astype(float) - ask_fill.astype(float)
        self.step_idx += 1
        r = self.cash + self.q * mid1 - w0 - c.phi * self.q**2 * c.dt
        done = self.step_idx >= c.n_steps
        if done:
            r = r - c.alpha * self.q**2
        self.ep_reward += r
        self.ep_fills[:, 0] += bid_fill
        self.ep_fills[:, 1] += ask_fill
        self.ep_abs_q += np.abs(self.q)
        self.ep_depth += d
        self.ep_fees += fee
        return r, done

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
            "fees": self.ep_fees.copy(),
        }

    # VecEnv API
    def reset(self):
        self._init_state()
        return self._obs()

    def step_async(self, actions):
        self._actions = np.asarray(actions, dtype=np.float64).reshape(self.num_envs, 2)

    def step_wait(self):
        r, done = self.step_depths(self.action_to_depth(self._actions))
        dones = np.full(self.num_envs, done)
        if done:
            term = self._obs()
            ep = self.ep_reward.copy()
            infos = [{"terminal_observation": term[k], "episode": {"r": float(ep[k]), "l": self.cfg.n_steps}}
                     for k in range(self.num_envs)]
            obs = self.reset()
        else:
            infos = [{} for _ in range(self.num_envs)]
            obs = self._obs()
        return obs, r.astype(np.float32), dones, infos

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
