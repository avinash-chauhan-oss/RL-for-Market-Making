"""paper/tables/replay.tex: held-out replay results (Mar 18-30) by maker fee or rebate, trade-through fills."""
import glob, json, sys
from pathlib import Path
import numpy as np
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "replay"
REB = [-2.0, 0.0, 1.0]  # negative = maker fee


def ppo(pattern):
    fs = sorted(glob.glob(str(R / pattern)))
    o = np.array([json.load(open(f))["test"]["objective"] for f in fs])
    if len(o) == 0:
        return None
    h = stats.t.ppf(0.975, len(o) - 1) * o.std(ddof=1) / np.sqrt(len(o)) if len(o) > 1 else float("nan")
    fills = np.mean([json.load(open(f))["test"]["fills"] for f in fs])
    return {"objective": o.mean(), "ci95": h, "fills": fills, "n": len(o)}


def num(x):
    return f"${x:.1f}$".replace("$-", "$-") if x >= 0 else f"$-${-x:.1f}"


def cell(r):
    if r is None:
        return "--", "--"
    return f"{num(100*r['objective'])} $\\pm$ {100*r['ci95']:.1f}", f"{r['fills']:.1f}"


rows = [("Calibrated CJ", lambda b, rb: b["CJ (calibrated)"]),
        ("\\quad quotes shifted by the fee or rebate", lambda b, rb: b.get("CJ (calibrated) net of rebate")),
        ("Calibrated DP with signal", lambda b, rb: b["DP + signal (calibrated)"]),
        ("\\quad quotes shifted by the fee or rebate", lambda b, rb: b.get("DP + signal (calibrated) net of rebate")),
        ("Empirical DP (measured fills and markouts)", lambda b, rb: b["Empirical DP (fills + markouts)"]),
        ("Fixed depth, tuned on training days", lambda b, rb: next(v for k, v in b.items() if k.startswith("Fixed"))),
        ("PPO trained in calibrated simulator$^b$", lambda b, rb: ppo("sim2real_s[0-9].json") if rb == 0 else None),
        ("PPO trained on replay", lambda b, rb: ppo(f"ppo_through_rb{rb:g}_rich_s[0-9].json"))]
L = ["\\begin{tabular}{l" + "rr" * len(REB) + "}", "\\toprule",
     " & " + " & ".join("\\multicolumn{2}{c}{" + ("Maker fee %g bp" % -rb if rb < 0 else ("No fee or rebate" if rb == 0 else "Rebate %g bp" % rb)) + "}" for rb in REB) + " \\\\",
     " ".join(f"\\cmidrule(lr){{{2+2*i}-{3+2*i}}}" for i in range(len(REB))),
     "Policy & " + " & ".join(["Objective & Fills"] * len(REB)) + " \\\\", "\\midrule"]
for lab, f in rows:
    cells = []
    for rb in REB:
        b = json.load(open(R / f"baselines_through_rb{rb:g}.json"))
        cells += cell(f(b, rb))
    L.append(lab + " & " + " & ".join(cells) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
(ROOT / "paper" / "tables" / "replay.tex").write_text("\n".join(L) + "\n")
print("\n".join(L))
