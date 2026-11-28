"""Sim-to-real: train PPO in the simulator calibrated to training days, test on held-out replay days."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize
from mmrl.env import MarketMakingVecEnv
from mmrl.replay import load_days, LinearSignal
from mmrl.calibrate import calibrate
from train_replay import TRAIN, TEST, make_cfg, evaluate, SB3Replay

p = argparse.ArgumentParser(); p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int, default=10_000_000)
a = p.parse_args()
torch.set_num_threads(1); torch.manual_seed(a.seed)
rcfg = make_cfg(0.0, "through")
tr = load_days(TRAIN, "bars_100ms"); sig = LinearSignal().fit(tr)
sim, info = calibrate(tr, rcfg, sig); del tr
venv = VecNormalize(MarketMakingVecEnv(sim, num_envs=64, seed=a.seed), norm_obs=False, norm_reward=True, gamma=1.0)
model = PPO("MlpPolicy", venv, n_steps=sim.n_steps, batch_size=2400, n_epochs=10, gamma=1.0, gae_lambda=0.95, learning_rate=3e-4,
            policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.0), seed=a.seed, device="cpu", verbose=0)
t0 = time.time(); model.learn(total_timesteps=a.steps); sec = time.time() - t0
te = load_days(TEST, "bars_100ms")
res = evaluate(SB3Replay(model), rcfg, te, sig)
out = ROOT / "results" / "replay"; out.mkdir(parents=True, exist_ok=True)
model.save(out / f"sim2real_s{a.seed}.zip")
(out / f"sim2real_s{a.seed}.json").write_text(json.dumps({"train_sec": sec, "test": res}, indent=1))
print(f"sim2real_s{a.seed}: test obj {res['objective']:.3f} ± {res['ci95']:.3f} fills {res['fills']:.1f}")
