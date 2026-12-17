"""Experiment settings. `base` is the closed-form model; each other preset breaks one assumption."""
from .env import MMConfig

BASE = dict(phi=0.5, alpha=0.01)

PRESETS = {
    "base": MMConfig(**BASE),
    # observable OU signal driving the midprice drift (alpha signal / predictive order flow)
    "signal": MMConfig(**BASE, signal_beta=10.0, signal_theta=5.0, signal_eta=5.0),
    # Merton-style jumps
    "jumps": MMConfig(**BASE, jump_rate=5.0, jump_std=2.0),
    # adverse selection: each fill moves the midprice against the market maker
    "adverse": MMConfig(**BASE, adverse_impact=0.1),
    # action latency of 3 steps
    "latency": MMConfig(**BASE, latency=3),
    # true fill decay is lower than the baseline assumes (baseline is computed with kappa = 1.5)
    "kappa_mis": MMConfig(**BASE, kappa=1.0),
    # latency with the pending quotes in the observation
    "latency_obs": MMConfig(**BASE, latency=3, obs_pending=True),
    # robust agent: trained on random kappa and adverse impact (evaluated on the fixed presets)
    "randomized": MMConfig(**BASE, randomize=True),
}

# parameters the *closed-form baseline* assumes (it always believes the base model)
BASELINE_ASSUMED = dict(kappa=1.5, arrival_rate=140.0)

# Reference model calibrated to Binance BTCUSDT perpetuals, 4-17 March 2024 (training days; Table 7):
# one step = 100 ms, one episode = 60 s, price unit = 100 USD per BTC, inventory unit = 0.01 BTC,
# so one unit of the objective is one US dollar.
BTC = dict(terminal_time=600.0, n_steps=600, s0=700.0, sigma=0.0257, arrival_rate=0.034, kappa=10.4,
           max_depth=0.30, phi=1e-5, alpha=1e-3, max_inventory=20)
BTC_SIGNAL = dict(signal_beta=1.0, signal_theta=0.108, signal_eta=0.0022)  # calibrated OU signal (R2 = 3.4%)
PRESETS.update({
    "btc_base": MMConfig(**BTC),
    "btc_signal": MMConfig(**BTC, **BTC_SIGNAL),
    "btc_adverse": MMConfig(**BTC, adverse_impact=0.5 * 0.0257),  # impact of half a step's volatility per fill
    "btc_latency": MMConfig(**BTC, latency=3),  # 300 ms
    "btc_kappa_mis": MMConfig(**{**BTC, "kappa": 0.7 * 10.4}),  # fills decay 30% more slowly than the fitted curve
})
BTC_ASSUMED = dict(kappa=10.4, arrival_rate=0.034)
