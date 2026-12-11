import numpy as np
from scipy.optimize import minimize
from seu.agents import nash_admm, project, weighted_sum
from seu.loop import run, history
from seu.sim import UniSim
from seu.twin import Twin, Comp, FP, FS


def problem(seed, M=5, n=12):
    g = np.random.default_rng(seed)
    G = g.gamma(1.0, 0.3, (M, n)) * (g.random((M, n)) < 0.7)
    kap, B = g.uniform(0.5, 2, n), float(n)
    xo = np.full(n, 1.0); chi = np.array([0, 0, 0, 0.05, 0])
    lo, hi = 0.4 * xo, 1.8 * xo
    c = g.normal(0, 1, M)
    d = c + (G * np.log1p(xo / kap)).sum(1) - chi * xo.sum() - 0.5
    return c, G, chi, kap, lo, hi, B, d, np.full(M, 1 / M)


def test_admm_matches_central_solver():
    for s in range(8):
        c, G, chi, kap, lo, hi, B, d, om = problem(s)
        f = lambda x: -(om * np.log(np.maximum(c + (G * np.log1p(x / kap)).sum(1) - chi * x.sum() - d, 1e-9))).sum()
        z, tr, _ = nash_admm(c, G, chi, kap, lo, hi, B, d, om, tol=1e-6, iters=5000)
        r = minimize(f, np.ones(len(kap)), method="SLSQP", bounds=list(zip(lo, hi)),
                     constraints={"type": "ineq", "fun": lambda x: B - x.sum()}, options=dict(ftol=1e-13, maxiter=500))
        assert abs(f(z) - r.fun) < 1e-5
        assert z.sum() <= B + 1e-6 and (z >= lo - 1e-9).all() and (z <= hi + 1e-9).all()
        u = c + (G * np.log1p(z / kap)).sum(1) - chi * z.sum()
        assert (u >= d - 1e-6).all()           # concession bound (Proposition 2)


def test_weighted_sum_is_optimal():
    c, G, chi, kap, lo, hi, B, d, om = problem(3)
    x = weighted_sum(G, chi, kap, lo, hi, B, om)
    f = lambda x: -(om @ ((G * np.log1p(x / kap)).sum(1) - chi * x.sum()))
    r = minimize(f, np.ones(len(kap)), method="SLSQP", bounds=list(zip(lo, hi)),
                 constraints={"type": "ineq", "fun": lambda x: B - x.sum()}, options=dict(ftol=1e-13))
    assert abs(f(x) - r.fun) < 1e-6


def test_recursive_update_equals_batch():
    """Sufficient statistics lose nothing: recursive = joint Gaussian posterior (Proposition 1)."""
    g = np.random.default_rng(0)
    Phi, Y = g.normal(size=(40, FP)), g.normal(size=(40, 4))
    Psi, y = g.normal(size=(40, FS)), (g.random(40) < 0.5).astype(float)
    c = Comp(np.zeros((FP, 4)), np.eye(FP), np.zeros(FS), np.eye(FS))
    for i in range(0, 40, 8):
        c = c.evidence(Phi[i:i + 8], Y[i:i + 8], Psi[i:i + 8], y[i:i + 8], np.ones(4))[2]
    assert np.allclose(c.M, np.linalg.solve(Phi.T @ Phi + np.eye(FP), Phi.T @ Y))


def test_inactive_experts_are_untouched():
    sim = UniSim(1000, T=6); _, hist, _, _ = history(sim)
    tw = Twin("rmrb").pretrain(hist)
    tw.C.append(tw._fresh()); tw.C[1].w = tw.C[1].w + 5; tw.pi = np.array([1.0, 0.0])
    before = tw.C[1].w.copy()
    tw.update(hist[-1])
    assert tw.cur == 0 and np.array_equal(before, tw.C[1].w)


def test_reproducible():
    a, b = run(1000, T=4), run(1000, T=4)
    assert np.array_equal(a["U"], b["U"])
