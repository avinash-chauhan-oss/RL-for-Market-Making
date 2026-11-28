"""Learning curves: evaluate PPO/SAC periodically during training (same settings as scripts/train.py).
Usage: python scripts/learning_curves.py --algo sac --preset base --seed 0 --steps 1000000 --every 50000
Writes results/curves/<algo>_<preset>_s<seed>.json with (steps, objective) pairs."""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize
from mmrl.env import MarketMakingVecEnv
from mmrl.presets import PRESETS
from mmrl.baselines import SB3Policy
from mmrl.evaluate import rollout, summarise

p = argparse.ArgumentParser()
p.add_argument("--algo", default="ppo"); p.add_argument("--preset", default="base"); p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=5_000_000); p.add_argument("--every", type=int, default=250_000)
a = p.parse_args()
torch.set_num_threads(1); torch.manual_seed(a.seed); np.random.seed(a.seed)
cfg = PRESETS[a.preset]
venv = VecNormalize(MarketMakingVecEnv(cfg, num_envs=64, seed=a.seed), norm_obs=False, norm_reward=True, gamma=1.0)
if a.algo == "ppo":
    model = PPO("MlpPolicy", venv, n_steps=cfg.n_steps, batch_size=1600, n_epochs=10, gamma=1.0, gae_lambda=0.95, learning_rate=3e-4,
                policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.0), seed=a.seed, device="cpu")
else:
    model = SAC("MlpPolicy", venv, buffer_size=1_000_000, batch_size=512, gamma=0.999, learning_rate=3e-4, train_freq=1,
                gradient_steps=8, learning_starts=10_000, policy_kwargs=dict(net_arch=[256, 256]), seed=a.seed, device="cpu")
curve = []


class Eval(BaseCallback):
    def __init__(self):
        super().__init__(); self.next = 0
    def _on_step(self):
        if self.num_timesteps >= self.next:
            r = summarise(rollout(SB3Policy(self.model), cfg, 2000, 10_000))
            curve.append((int(self.num_timesteps), float(r["objective"])))
            self.next += a.every
            out = ROOT / "results" / "curves"; out.mkdir(parents=True, exist_ok=True)
            (out / f"{a.algo}_{a.preset}_s{a.seed}.json").write_text(json.dumps({"args": vars(a), "curve": curve}))
        return True


model.learn(total_timesteps=a.steps, callback=Eval())
r = summarise(rollout(SB3Policy(model), cfg, 2000, 10_000)); curve.append((a.steps, float(r["objective"])))
(ROOT / "results" / "curves" / f"{a.algo}_{a.preset}_s{a.seed}.json").write_text(json.dumps({"args": vars(a), "curve": curve, "done": True}))
print(a.algo, a.preset, a.seed, curve[-1])
