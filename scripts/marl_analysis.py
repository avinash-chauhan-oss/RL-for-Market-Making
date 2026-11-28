"""Competing market makers: baselines and learned outcomes -> results/multi/summary.json, paper/tables/marl.tex."""
import glob, json, sys
from pathlib import Path
import numpy as np
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from stable_baselines3 import PPO
from mmrl.presets import PRESETS
from mmrl.multi import rollout_multi
from mmrl.baselines import CarteaJaimungalPolicy

cfg = PRESETS["base"]; M_DIR = ROOT / "results" / "multi"
cj = CarteaJaimungalPolicy(cfg)


def cj_obs(markup):
    def f(obs):
        q = np.rint(obs[:, 0] * cfg.max_inventory); k = int(round((obs[0, 1] + 1) / 2 * cfg.n_steps))
        return np.clip(cj.depths_at(q, k) - (1 - markup) / cfg.kappa, 0, cfg.max_depth)
    return f


def ppo_pol(path):
    m = PPO.load(path, device="cpu")
    return lambda obs: (np.clip(m.predict(obs, deterministic=True)[0], -1, 1) + 1) * 0.5 * cfg.max_depth


def summ(s):
    return {"per_maker": s["objective"].mean(0).tolist(), "total": float(s["objective"].sum(1).mean()),
            "best_depth": float(s["best_depth"].mean()), "fills": float(s["fills"].sum(1).mean())}


def seeds(pattern, f):
    v = np.array([f(json.load(open(p))) for p in sorted(glob.glob(str(M_DIR / pattern)))])
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return float(v.mean()), float(h), len(v)


out = {}
for M in [1, 2, 3]:
    out[f"cj_m{M}"] = summ(rollout_multi([cj_obs(1.0)] * M, cfg, 10_000, 777))
    if M > 1:
        out[f"cj0_m{M}"] = summ(rollout_multi([cj_obs(0.0)] * M, cfg, 10_000, 777))
# cross-play: a self-play agent against closed-form CJ makers
cross = [summ(rollout_multi([ppo_pol(M_DIR / f"selfplay_m2_s{s}.zip"), cj_obs(1.0)], cfg, 10_000, 777)) for s in range(5)]
out["cross_selfplay_vs_cj"] = {"selfplay": float(np.mean([c["per_maker"][0] for c in cross])), "cj": float(np.mean([c["per_maker"][1] for c in cross]))}
for M in [2, 3]:
    out[f"selfplay_m{M}"] = {"per_maker": seeds(f"selfplay_m{M}_s[0-4].json", lambda d: np.mean(d["objective_per_maker"])),
                             "best_depth": seeds(f"selfplay_m{M}_s[0-4].json", lambda d: d["best_depth"]),
                             "fills": seeds(f"selfplay_m{M}_s[0-4].json", lambda d: sum(d["fills_per_maker"]))}
    out[f"br_m{M}"] = {"br": seeds(f"br_m{M}_vs_selfplay_m{M}_s*_s*.json", lambda d: d["objective_per_maker"][0]),
                       "others": seeds(f"br_m{M}_vs_selfplay_m{M}_s*_s*.json", lambda d: np.mean(d["objective_per_maker"][1:])),
                       "br_depth": seeds(f"br_m{M}_vs_selfplay_m{M}_s*_s*.json", lambda d: d["mean_depth_per_maker"][0]),
                       "best_depth": seeds(f"br_m{M}_vs_selfplay_m{M}_s*_s*.json", lambda d: d["best_depth"])}
out["br_m2_vs_cj"] = {"br": seeds("br_m2_vs_cj_s*.json", lambda d: d["objective_per_maker"][0]),
                      "cj": seeds("br_m2_vs_cj_s*.json", lambda d: d["objective_per_maker"][1]),
                      "best_depth": seeds("br_m2_vs_cj_s*.json", lambda d: d["best_depth"])}
(M_DIR / "summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
