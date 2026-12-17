"""Deviation-and-punishment test for the self-play market makers (Calvano et al. 2020, Sec. V).

Two makers play the self-play PPO policy. At step K0 maker 0 deviates for one step by quoting half
the rival's previous depth on both sides; afterwards both follow the policy again. We compare with
the same episodes (identical random numbers) without the deviation and report the rival's quoted
depths after the deviation (a punishment shows up as tighter rival quotes) and the deviator's
payoff from K0 to the end. Writes results/multi/deviation.json."""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stable_baselines3 import PPO  # noqa: E402

from mmrl.multi import MultiMakerVecEnv  # noqa: E402
from mmrl.presets import PRESETS  # noqa: E402

cfg = PRESETS["base"]
K0, H, G, SEED = 100, 30, 20_000, 777


def run(model, deviate):
    env = MultiMakerVecEnv(cfg, G, 2, SEED)
    env.reset()
    rival_depth = np.zeros((cfg.n_steps, 2))
    rew0_after = np.zeros(G)
    for k in range(cfg.n_steps):
        o = env.all_obs()
        a, _ = model.predict(o.reshape(-1, 4), deterministic=True)
        d = env.to_depth(a).reshape(G, 2, 2)
        if deviate and k == K0:
            d[:, 0] = 0.5 * env.prev[:, 1]  # undercut the rival's last quotes by half
        r, _ = env.step_depths(d)
        rival_depth[k] = env.prev[:, 1].mean(0)
        if k >= K0:
            rew0_after += r[:, 0]
    return rival_depth, rew0_after


out = []
for z in sorted(glob.glob(str(ROOT / "results" / "multi" / "selfplay_m2_s?.zip"))):
    m = PPO.load(z, device="cpu")
    base_d, base_r = run(m, False)
    dev_d, dev_r = run(m, True)
    diff = (dev_d - base_d).sum(1)  # change in the rival's bid + ask depth (round-trip spread)
    out.append(dict(model=Path(z).stem, rival_spread_change=diff[K0:K0 + H].tolist(),
                    deviation_step_gain=float((dev_r - base_r).mean()), base_spread=float(base_d[K0 - 1].sum())))
    print(out[-1]["model"], "rival spread change next 5 steps", np.round(diff[K0:K0 + 6], 4),
          "deviator gain from K0 to T", round(out[-1]["deviation_step_gain"], 4), flush=True)
(ROOT / "results" / "multi" / "deviation.json").write_text(json.dumps(out, indent=1))
