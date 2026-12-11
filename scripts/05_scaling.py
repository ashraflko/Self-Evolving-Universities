"""Experiment 6: cost and exactness of the negotiation as the university grows."""
from common import *
import time
from scipy.optimize import minimize
from seu.sim import UniSim
from seu.loop import history
from seu.twin import Twin
from seu.agents import surrogate, nash_admm, Planner
R, TR = [], []
for P in [8, 16, 32, 64, 128, 256]:
    for seed in range(10):
        sim = UniSim(seed, P=P, T=1, n_mean=100); o, hist, _, _ = history(sim)
        tw = Twin("rmrb").pretrain(hist); t0 = time.perf_counter(); tw.update(hist[-1]); tu = time.perf_counter() - t0
        pl = Planner("nash", scale=SCALE); xo, prev, lo, hi = pl.box(o); c, g, chi, kap = surrogate(tw, o, xo)
        c, g, chi = c / SCALE, g / SCALE[:, None, None], chi / SCALE
        d = c + (g * np.log1p(xo / kap)).sum((1, 2)) - chi * xo.sum() - 0.5; om = np.full(5, 0.2)
        f = lambda x: -(om * np.log(np.maximum(c + (g * np.log1p(x.reshape(P, 4) * sc / kap)).sum((1, 2)) - chi * x.sum() * sc - d, 1e-9))).sum()
        sc = o.budget / (4 * P)
        t0 = time.perf_counter(); x, tr, _ = nash_admm(c, g, chi, kap, lo, hi, o.budget, d, om); ta = time.perf_counter() - t0
        gap = np.nan; tight = nash_admm(c, g, chi, kap, lo, hi, o.budget, d, om, tol=1e-7, iters=20000)[0]
        self_gap = f(x / sc) - f(tight / sc)  # against the same solver run to 1e-7
        if P <= 16:                       # central solver as ground truth where it is affordable
            s = minimize(f, (xo / sc).ravel(), method="SLSQP", bounds=list(zip((lo / sc).ravel(), (hi / sc).ravel())),
                         constraints={"type": "ineq", "fun": lambda v: 4 * P - v.sum()}, options=dict(ftol=1e-12, maxiter=300))
            gap = f(x / sc) - s.fun
        R.append(dict(P=P, seed=seed, decisions=4 * P, iters=len(tr), admm_ms=1e3 * ta, update_ms=1e3 * tu, objective_gap=gap, self_gap=self_gap))
        if P in (8, 256) : TR += [dict(P=P, seed=seed, it=i + 1, primal=a, dual=b) for i, (a, b) in enumerate(tr)]
D = pd.DataFrame(R); D.to_csv(res("scaling.csv"), index=False); pd.DataFrame(TR).to_csv(res("admm_trace.csv"), index=False)
print(D.groupby("P")[["iters", "admm_ms", "update_ms", "objective_gap", "self_gap"]].agg(["median", "max"]).round(6).to_string())
