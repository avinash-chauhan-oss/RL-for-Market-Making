"""Calibrate the reference simulator (with an alpha signal) to replay data.

Fitted on training days only:
  sigma   : std of one-second mid changes (price units per sqrt(second))
  lambda, kappa : P(trade through depth delta within one second) ~ lambda dt exp(-kappa delta),
                  log-linear fit on delta in [0.02, 0.30] (i.e. $2-$30 per BTC)
  signal  : y_t = fitted expected one-second mid change (LinearSignal); its AR(1) dynamics give
            theta and eta of an OU factor, and beta = 1 so that drift = y.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .env import MMConfig
from .replay import LinearSignal, ReplayConfig


def calibrate(data: dict, rcfg: ReplayConfig, signal: LinearSignal | None = None) -> tuple[MMConfig, dict]:
    mid, day = data["mid"], data["day_id"]
    same = np.roll(day, -1) == day
    dm = (np.roll(mid, -1) - mid)[same]
    sigma = float(dm.std())

    deltas = np.linspace(0.02, 0.30, 15)
    pb = np.array([np.mean((np.roll(data["min_sell"], -1) < mid - d)[same]) for d in deltas])
    pa = np.array([np.mean((np.roll(data["max_buy"], -1) > mid + d)[same]) for d in deltas])
    p = 0.5 * (pb + pa)
    slope, intercept = np.polyfit(deltas, np.log(p), 1)
    kappa, lam = float(-slope), float(np.exp(intercept))

    signal = signal or LinearSignal().fit(data, rcfg.signal_halflife)
    y = signal.predict(data)
    y0, y1 = y[:-1][same[:-1]], y[1:][same[:-1]]
    rho = float(np.dot(y0, y1) / np.dot(y0, y0))
    theta = float(1 - rho)  # per second (dt = 1)
    eta = float(np.std(y1 - rho * y0))

    cfg = MMConfig(
        terminal_time=float(rcfg.n_steps), n_steps=rcfg.n_steps, s0=float(np.median(mid)), sigma=sigma,
        arrival_rate=min(lam, 1.0), kappa=kappa, max_depth=rcfg.max_depth, phi=rcfg.phi, alpha=rcfg.alpha,
        max_inventory=rcfg.max_inventory, signal_beta=1.0, signal_theta=theta, signal_eta=eta,
    )
    info = {"sigma": sigma, "lambda": lam, "kappa": kappa, "theta": theta, "eta": eta, "signal_r2": signal.r2,
            "signal_coef": signal.coef.tolist(), "signal_sd": signal.scale,
            "fill_curve": {"delta": deltas.tolist(), "p_bid": pb.tolist(), "p_ask": pa.tolist()}}
    return cfg, info


def without_signal(cfg: MMConfig) -> MMConfig:
    return dataclasses.replace(cfg, signal_beta=0.0)
