"""LaTeX tables for the journal revision: paper/tables/{modelbased,risk}.tex.
Reads results/model_based.json, results/screen.json and results/main_table.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
mb = json.loads((ROOT / "results" / "model_based.json").read_text())
sc = json.loads((ROOT / "results" / "screen.json").read_text())
main = json.loads((ROOT / "results" / "main_table.json").read_text())
ppo_beta = {r["value"] if r["value"] is not None else 10.0: r["ppo"] for r in sc if r["preset"] == "signal"}
dp10 = mb["signal"]["DP optimum"]["objective"]

L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Model-based correction for the alpha signal. Panel A: expected objective as the signal strength $\beta$ varies (first-order solution with the true parameters; PPO: mean over 3 seeds, 10 at $\beta=10$). Panel B: the first-order solution built on a mis-estimated signal strength $\hat\beta$ or mean-reversion speed $\hat\theta$, evaluated in the market with $\beta=10$, $\theta=5$; in parentheses, the share of the optimum (%s). PPO, which needs neither parameter, earns %.2f (%.1f\%%).}" % (f"{dp10:.2f}", main["signal"]["PPO"]["objective"], 100 * main["signal"]["PPO"]["objective"] / dp10),
     r"\label{tab:modelbased}", r"\small",
     r"\begin{tabular}{lrrrr}", r"\toprule",
     r"\multicolumn{5}{l}{\emph{A. Signal strength}}\\",
     r"$\beta$ & CJ & First-order solution & PPO & Exact optimum (DP) \\", r"\midrule"]
for b, v in mb["beta_sweep"].items():
    L.append(f"{float(b):g} & {v['CJ']['objective']:.2f} & {v['CJ alpha (first order)']['objective']:.2f} & {ppo_beta[float(b)]:.2f} & {v['DP optimum']['objective']:.2f} \\\\")
L += [r"\midrule", r"\multicolumn{5}{l}{\emph{B. Mis-estimated parameters (true $\beta=10$, $\theta=5$)}}\\",
      r"Assumed & \multicolumn{2}{r}{Objective} & \multicolumn{2}{r}{Share of optimum} \\", r"\midrule"]
for key, sym in [("signal_beta", r"\hat\beta"), ("signal_theta", r"\hat\theta")]:
    vals = dict(mb["param_error"][key])
    if key == "signal_beta":
        vals["10.0"] = mb["signal"]["CJ alpha (first order)"]
    for k in sorted(vals, key=float):
        o = vals[k]["objective"]
        L.append(f"${sym}={float(k):g}$ & \\multicolumn{{2}}{{r}}{{{o:.2f}}} & \\multicolumn{{2}}{{r}}{{{100 * o / dp10:.1f}\\%}} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(ROOT / "paper" / "tables" / "modelbased.tex").write_text("\n".join(L) + "\n")

risk = mb["risk"]
G = [0.01, 0.05, 0.1]
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Alpha-signal setting under different inventory aversions $\phi$: criterion~\eqref{eq:objective}, mean and standard deviation of terminal PnL, and the certainty equivalent $-\gamma^{-1}\log\E[e^{-\gamma\,\mathrm{PnL}}]$ of terminal PnL under exponential utility with risk aversion $\gamma$. CVaR$_{5\%}$: mean PnL in the worst 5\% of episodes; MAP: mean absolute position \citep{cartea2015riskmetrics}. PPO: mean over seeds (10 at $\phi=0.5$, 5 otherwise). Bold: best certainty equivalent across all policies and all $\phi$ in the column.}",
     r"\label{tab:risk}", r"\small", r"\setlength{\tabcolsep}{4pt}",
     r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{llrrrrr" + "r" * len(G) + "}", r"\toprule",
     r"$\phi$ & Policy & Objective & PnL & PnL sd & CVaR$_{5\%}$ & MAP & " + " & ".join(f"CE, $\\gamma={g:g}$" for g in G) + r" \\", r"\midrule"]
best = {g: max(r[f"ce_{g}"] for p in risk for k, r in risk[p].items() if k != "CJ + signal skew") for g in G}
best_cj = {g: max(risk[p]["CJ"][f"ce_{g}"] for p in risk) for g in G}
names = [("CJ", "CJ"), ("CJ alpha (first order)", "First-order solution"), ("DP optimum", "Exact optimum (DP)"), ("PPO", "PPO")]
for p in sorted(risk, key=float):
    first = True
    for k, lab in names:
        if k not in risk[p]:
            continue
        r = risk[p][k]
        ce = []
        for g in G:
            x = f"{r[f'ce_{g}']:.1f}"
            ce.append(f"\\textbf{{{x}}}" if abs(r[f"ce_{g}"] - best[g]) < 1e-9 else x)
        L.append((f"{float(p):g}" if first else "") + f" & {lab} & {r['objective']:.2f} & {r['pnl']:.1f} & {r['pnl_sd']:.1f} & {r['cvar_5']:.1f} & {r['map']:.2f} & " + " & ".join(ce) + r" \\")
        first = False
    L.append(r"\addlinespace")
L[-1] = r"\bottomrule"
L += [r"\end{tabular}}", r"\end{table}"]
(ROOT / "paper" / "tables" / "risk.tex").write_text("\n".join(L) + "\n")
print("best CE", best, "best CJ CE", best_cj)
for p in risk:
    if "PPO" in risk[p]:
        print(p, {g: round(100 * (risk[p]["PPO"][f"ce_{g}"] / risk[p]["DP optimum"][f"ce_{g}"] - 1), 2) for g in G})
