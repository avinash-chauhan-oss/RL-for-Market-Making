"""Nash benchmark for the competing-makers section: symmetric Markov-perfect equilibrium of the 2-maker game (full information: both
inventories observed) by iterated exact best responses on a depth grid. Reference model."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmrl.presets import PRESETS
from mmrl.baselines import CarteaJaimungalPolicy
c = PRESETS['base']; Q = c.max_inventory; nq = 2*Q+1; dt = c.dt; lam = c.arrival_rate*dt; k = c.kappa
TICK = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
grid = np.arange(0, c.max_depth + 1e-9, TICK); BIG = 1e9
qs = np.arange(-Q, Q+1).astype(float)
Q1, Q2 = np.meshgrid(qs, qs, indexing='ij')
def shift(A, d1, d2):  # A[q1+d1, q2+d2] with clipping (fills at limits are disabled anyway)
    i1 = np.clip(np.arange(nq)+d1, 0, nq-1); i2 = np.clip(np.arange(nq)+d2, 0, nq-1)
    return A[np.ix_(i1, i2)]
def side_probs(d1, d2, can1, can2):
    d1 = np.where(can1, d1, BIG); d2 = np.where(can2, d2, BIG)
    m = np.minimum(d1, d2); base = lam*np.exp(-k*np.minimum(m, 50))
    base = np.where(m >= BIG, 0, base)
    p1 = np.where(d1 < d2, base, np.where(d1 == d2, base/2, 0)); p2 = np.where(d2 < d1, base, np.where(d1 == d2, base/2, 0))
    return p1, p2
def best_response(D2b, D2a, return_values=False):
    """Maker 1's exact best response to rival policy (D2b, D2a)[n, i1, i2]. Returns its policy and V."""
    V = -c.alpha*Q1**2
    Pb = np.zeros((c.n_steps, nq, nq)); Pa = np.zeros_like(Pb)
    canb1, cana1 = Q1 < Q, Q1 > -Q; canb2, cana2 = Q2 < Q, Q2 > -Q
    for n in range(c.n_steps-1, -1, -1):
        C = lambda d1, d2: -c.phi*shift(Q1,d1,d2)**2*dt + shift(V,d1,d2)  # running penalty on q1 after
        # outcomes: bid side o_b in {none, 1 fills, 2 fills}, ask side o_a likewise
        Cv = {(b,a): C(int(b=='1')-int(a=='1'), int(b=='2')-int(a=='2')) for b in 'n12' for a in 'n12'}
        db = np.full((nq,nq), 1/k); da = np.full((nq,nq), 1/k)
        for sweep in range(3):
            for side in ('b','a'):
                best = np.full((nq,nq), -np.inf); arg = np.zeros((nq,nq))
                for g in grid:
                    if side=='b': xb, xa = np.full((nq,nq), g), da
                    else: xb, xa = db, np.full((nq,nq), g)
                    pb1, pb2 = side_probs(xb, D2b[n], canb1, canb2); pa1, pa2 = side_probs(xa, D2a[n], cana1, cana2)
                    Pbo = {'n':1-pb1-pb2, '1':pb1, '2':pb2}; Pao = {'n':1-pa1-pa2, '1':pa1, '2':pa2}
                    val = 0
                    for b in 'n12':
                        for a in 'n12':
                            cash = (xb if b=='1' else 0) + (xa if a=='1' else 0)
                            val = val + Pbo[b]*Pao[a]*(cash + Cv[(b,a)])
                    better = val > best; best = np.where(better, val, best); arg = np.where(better, g, arg)
                if side=='b': db = arg
                else: da = arg
        Pb[n], Pa[n] = db, da; V = best
    return Pb, Pa, V
def mirror(P): return np.transpose(P, (0, 2, 1))
cj = CarteaJaimungalPolicy(c)
D_b = np.stack([np.repeat(cj.depths_at(qs, n)[:, :1], nq, 1) for n in range(c.n_steps)])
D_a = np.stack([np.repeat(cj.depths_at(qs, n)[:, 1:], nq, 1) for n in range(c.n_steps)])
j0 = Q
hist = []
n_iter = int(sys.argv[2]) if len(sys.argv) > 2 else 60
for it in range(n_iter):
    t0 = time.time()
    Pb, Pa, V = best_response(mirror(D_b), mirror(D_a))
    change = float(np.abs(Pb - D_b).mean() + np.abs(Pa - D_a).mean()) / 2
    hist.append(dict(iter=it, value=float(V[j0, j0]), spread=float(Pb[0, j0, j0] + Pa[0, j0, j0]), change=change))
    print(hist[-1], f"({time.time()-t0:.0f}s)", flush=True)
    D_b, D_a = Pb, Pa  # best-response iteration
# exploitability of the final symmetric profile: gain of one more best response against it
Pb2, Pa2, V2 = best_response(mirror(D_b), mirror(D_a))
# value of the profile itself: evaluate maker 1 playing D against D (policy evaluation via a BR restricted to D)
out = dict(tick=TICK, history=hist, last_values=[h["value"] for h in hist[-6:]],
           value_final=float(np.mean([h["value"] for h in hist[-6:]])), spread_final=hist[-1]["spread"])
(ROOT / "results" / "multi").mkdir(parents=True, exist_ok=True)
(ROOT / "results" / "multi" / f"nash_m2_tick{TICK}.json").write_text(json.dumps(out, indent=1))
print("written", out["value_final"])
