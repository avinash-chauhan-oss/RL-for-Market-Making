# When Does Deep Reinforcement Learning Beat Closed-Form Market Making?

Code, results and paper source for the preprint
**"When Does Deep Reinforcement Learning Beat Closed-Form Market Making? Misspecification, Competition, and a Bitcoin Replay"**
by Avinash Chauhan (IISER Thiruvananthapuram). The compiled paper is [`paper/main.pdf`](paper/main.pdf), and the preprint is on [SSRN](https://ssrn.com/abstract=7765341).

## What the paper does

1. **Controlled misspecification.** Starting from the Cartea–Jaimungal market-making model (optimal quotes in closed form), we compute the exact optimum of the simulator by dynamic programming and break one assumption at a time: an alpha signal, adverse selection, latency, a mis-calibrated fill rate, and jumps (negative control). PPO (10 seeds) and SAC (5 seeds) are compared with the closed form, a tuned Avellaneda–Stoikov strategy, hand-crafted corrections and the DP oracle.
2. **Competing market makers.** Self-play PPO makers compete for the same order flow; best-response training measures how exploitable the learned outcome is.
3. **Bitcoin replay.** Binance BTCUSDT perpetual futures, 4–30 March 2024, 100 ms bars, trade-through fills. Everything is fitted on training days and evaluated on held-out days.

## Layout

| Path | Contents |
| --- | --- |
| `mmrl/env.py` | Vectorised single-maker simulator (Stable-Baselines3 `VecEnv`) with all misspecifications |
| `mmrl/baselines.py` | Closed-form CJ, Avellaneda–Stoikov, fixed depth, signal-skew and impact-widening corrections |
| `mmrl/dp.py` | Exact discrete-time dynamic-programming optimum (DP oracle) |
| `mmrl/multi.py` | Competing-market-makers environment |
| `mmrl/replay.py`, `mmrl/calibrate.py`, `mmrl/dp_empirical.py` | Historical replay, model calibration, empirical-fill DP baseline |
| `mmrl/presets.py` | The experimental settings |
| `scripts/` | Training, evaluation, aggregation, figures and tables (one entry point per experiment, see below) |
| `results/` | All evaluation results (JSON) and trained models (`.zip`) used in the paper |
| `paper/` | LaTeX source, figures and tables |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Everything runs on CPU. One 5M-step PPO run in the simulator takes 2–3 minutes on one core.

## Reproducing the results

Simulator study (main grid, extra settings, sweeps, SAC):
```bash
scripts/run_grid.sh ppo 5000000 "base signal jumps adverse latency kappa_mis" 10
scripts/run_grid.sh ppo 5000000 "latency_obs randomized" 10
SEEDS=3 scripts/run_sweep.sh
scripts/run_grid.sh sac 300000 "base signal jumps adverse latency kappa_mis" 5
python scripts/aggregate.py && python scripts/aggregate.py --latex
python scripts/transfer.py
python scripts/sanity_table.py
python scripts/figures.py
# journal revision: model-based corrections, risk and the screening diagnostic
scripts/queue_risk.sh              # PPO on the signal setting at phi = 2 and 10 (5 seeds each)
python scripts/model_based.py      # first-order alpha and impact-aware closed forms, parameter error, CARA certainty equivalents
python scripts/screen.py           # attainable gain vs PPO gain over all settings with a DP optimum
python scripts/revision_tables.py && python scripts/revision_figures.py
python scripts/quadratic_gain.py  # exact gain vs misspecification size (Proposition 1, Figure 'quadratic')
scripts/queue_btc.sh               # PPO on the BTC-calibrated simulator (5 settings x 5 seeds)
python scripts/btc_table.py        # BTC-calibrated grid: CJ, model-based correction, DP optimum, PPO
```

Competing market makers:
```bash
scripts/run_multi.sh
python scripts/marl_analysis.py
python scripts/nash_benchmark.py 0.05 50 && python scripts/nash_benchmark.py 0.025 50   # 2-maker Markov equilibrium
python scripts/deviation_test.py   # one-step undercut and punishment test for the self-play makers
```

Bitcoin replay (downloads public data from data.binance.vision, about 0.5 GB of bars):
```bash
BAR_MS=100 python scripts/data_pipeline.py 2024-03-04 2024-03-30
python scripts/replay_baselines.py
scripts/queue_replayhp.sh      # hyperparameter selection on the validation days
scripts/queue_fees.sh          # maker-fee scenarios (2 bp and 1 bp fee), added in the December 2026 revision
python scripts/replay_cluster.py   # fill clustering conditioned on volatility (Appendix F)
scripts/queue_replay.sh        # PPO on replay (5 seeds per rebate) and sim-to-real PPO
python scripts/replay_table.py && python scripts/replay_figures.py && python scripts/appendix_tables.py
```

Paper:
```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

All scripts skip runs whose result file already exists, so they can be interrupted and restarted (`scripts/resume_all.sh` restarts any unfinished queue).

## Citation

```bibtex
@misc{chauhan2026rlmm,
  author = {Chauhan, Avinash},
  title  = {When Does Deep Reinforcement Learning Beat Closed-Form Market Making? Misspecification, Competition, and a Bitcoin Replay},
  year   = {2026},
  note   = {SSRN preprint 7765341},
  url    = {https://ssrn.com/abstract=7765341}
}
```

## License

MIT, see `LICENSE`.
