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
