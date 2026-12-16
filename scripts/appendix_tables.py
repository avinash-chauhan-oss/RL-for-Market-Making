"""Appendix tables: full simulator results with intervals; replay results for every fill rule and rebate."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; T = ROOT / "paper" / "tables"
tab = json.loads((ROOT / "results" / "main_table.json").read_text())
names = {"base": "No misspecification", "signal": "Alpha signal", "jumps": "Jumps (control)", "adverse": "Adverse selection",
         "latency": "Latency", "kappa_mis": "Mis-calibrated fills"}
L = ["\\begin{longtable}{lrrrrrc}", "\\caption{Full simulator results: objective with 95\\% interval (over evaluation episodes for deterministic baselines, over seeds for RL), mean terminal PnL, its standard deviation across episodes, their ratio (a per-episode Sharpe ratio), and mean absolute inventory.}\\label{tab:full}\\\\", "\\toprule", "Policy & Objective (95\\% CI) & PnL & PnL sd & PnL/sd & Mean $|q|$ & Seeds \\\\", "\\midrule\\endfirsthead", "\\caption[]{(continued)}\\\\", "\\toprule", "Policy & Objective (95\\% CI) & PnL & PnL sd & PnL/sd & Mean $|q|$ & Seeds \\\\", "\\midrule\\endhead"]
for k in ["base", "jumps", "latency", "kappa_mis", "adverse", "signal"]:
    L.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{names[k]}}}}} \\\\")
    for b, r in tab[k].items():
        b = b.replace("1/kappa", "$1/\\kappa$").replace("gamma", "$\\gamma$").replace("kappa)", "$\\kappa$)")
        L.append(f"\\quad {b} & {r['objective']:.2f} $\\pm$ {r['ci95']:.2f} & {r['pnl']:.2f} & {r['pnl_std']:.2f} & {r['pnl']/r['pnl_std']:.1f} & {r['mean_abs_q']:.2f} & {r['n_seeds'] or '--'} \\\\")
L += ["\\bottomrule", "\\end{longtable}"]
(T / "full.tex").write_text("\n".join(L) + "\n")
R = ROOT / "results" / "replay"
RBS = ["-2", "-1", "0", "0.25", "0.5", "1"]
L = ["\\begin{tabular}{llrrrrrr}", "\\toprule", " & & \\multicolumn{2}{c}{Maker fee} & \\multicolumn{4}{c}{Maker rebate} \\\\", "\\cmidrule(lr){3-4} \\cmidrule(lr){5-8}", "Fill rule & Policy & 2 bp & 1 bp & 0 bp & 0.25 bp & 0.5 bp & 1 bp \\\\", "\\midrule"]
for rule in ["through", "at"]:
    bs = {rb: (json.loads((R / f"baselines_{rule}_rb{rb}.json").read_text()) if (R / f"baselines_{rule}_rb{rb}.json").exists() else {}) for rb in RBS}
    keys = [k for k in bs["1"] if not k.startswith("_")]
    for k in keys:
        lab = "Fixed depth (tuned)" if k.startswith("Fixed") else k
        cells = []
        for rb, b in bs.items():
            m = next((v for kk, v in b.items() if (kk.startswith("Fixed") and k.startswith("Fixed")) or kk == k), None)
            cells.append("--" if m is None else (f"{100*m['objective']:.1f}" if m["objective"] >= 0 else f"$-${-100*m['objective']:.1f}"))
        L.append(f"{'Through' if rule == 'through' else 'At'} & {lab} & " + " & ".join(cells) + " \\\\")
    import glob, numpy as np
    def ppo_cells(pat):
        cs = []
        for rb in RBS:
            fs = sorted(glob.glob(str(R / pat.format(rb=rb))))
            if not fs:
                cs.append("--"); continue
            o = 100 * np.mean([json.loads(open(f).read())["test"]["objective"] for f in fs])
            cs.append(f"{o:.1f}" if o >= 0 else f"$-${-o:.1f}")
        return cs
    L.append(f"{'Through' if rule == 'through' else 'At'} & PPO trained on replay & " + " & ".join(ppo_cells(f"ppo_{rule}_rb{{rb}}_rich_s[0-9].json")) + " \\\\")
    if rule == "through":
        L.append("Through & PPO trained in calibrated simulator & " + " & ".join(ppo_cells("sim2real_s[0-9].json") if False else ["--", "--", f"$-${-100*np.mean([json.loads(open(f).read())['test']['objective'] for f in glob.glob(str(R / 'sim2real_s[0-9].json'))]):.1f}", "--", "--", "--"]) + " \\\\")
    L.append("\\midrule" if rule == "through" else "")
L += ["\\bottomrule", "\\end{tabular}"]
(T / "replay_full.tex").write_text("\n".join(l for l in L if l) + "\n")
