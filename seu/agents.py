"""Multi-agent deliberation: role agents, Nash bargaining by consensus ADMM, comparators."""
import numpy as np
from .twin import KAP

AGENTS = ["Academic", "Student success", "Research", "Finance", "Equity and wellbeing"]
FEE, GRANT, CHI = 1.0, 0.25, 0.04


def utilities(n, stocks, ret_n, ret_dis, spend):
    """Raw stakeholder indices u_1..u_5 from outcomes (used for planning and for scoring)."""
    sh, N = n / n.sum(), n.sum()
    return np.array([sh @ (0.8 * stocks[:, 0] + 0.2 * stocks[:, 2]), ret_n.sum() / N, stocks[:, 1].mean(),
                     FEE * ret_n.sum() / N + GRANT * stocks[:, 1].mean() - CHI * spend / N,
                     0.5 * ret_dis + 0.5 * sh @ stocks[:, 3]])


def surrogate(model, o, x):
    """u_m(x') ~ c_m + sum g_m log(1+x'/kap) - chi_m sum x' around x."""
    s1, G, ret, gR, rd, gD = model.response(o, x)
    P, N, sh = len(o.n), o.n.sum(), o.n / o.n.sum()
    kap = (o.n * o.cost)[:, None] * KAP
    g = np.stack([sh[:, None] * (0.8 * G[:, 0] + 0.2 * G[:, 2]), gR / N, G[:, 1] / P,
                  FEE * gR / N + GRANT * G[:, 1] / P, 0.5 * gD + 0.5 * sh[:, None] * G[:, 3]])
    chi = np.array([0, 0, 0, CHI / N, 0])
    u = utilities(o.n, s1, ret, rd, x.sum())
    c = u - (g * np.log1p(x / kap)).sum((1, 2)) + chi * x.sum()
    return c, g, chi, kap


def project(v, lo, hi, B):
    """Euclidean projection on {lo<=z<=hi, sum z<=B}."""
    z = np.clip(v, lo, hi)
    if z.sum() <= B:
        return z
    a, b = 0.0, (v - lo).max()
    for _ in range(60):
        m = 0.5 * (a + b)
        if np.clip(v - m, lo, hi).sum() > B:
            a = m
        else:
            b = m
    return np.clip(v - b, lo, hi)


def agent_prox(c, g, chi, kap, v, rho, om, m=None, tol=1e-9):
    """argmax om*log(U(x)) - rho/2|x-v|^2 for every agent.

    Given lambda = om/U the maximiser is the positive root of a quadratic, so each
    agent solves one scalar equation log(lambda*U(x(lambda))/om)=0, increasing in lambda.
    """
    M = len(c); n = v[0].size
    g, v, k, om = g.reshape(M, n), v.reshape(M, n), kap.reshape(1, n), np.asarray(om, float)
    lo, hi = np.full(M, -30.0), np.full(M, 30.0)
    m = np.zeros(M) if m is None else m.copy()
    for _ in range(80):                       # safeguarded Newton on log(lambda)
        l = np.exp(m)[:, None]
        b = v - l * chi[:, None] / rho
        rt = np.sqrt((b + k) ** 2 + 4 * l * g / rho)
        x = 0.5 * (b - k + rt); pos = x > 0; x = np.where(pos, x, 0)
        U = c + (g * np.log1p(x / k)).sum(1) - chi * x.sum(1)
        F = np.where(U > 0, m + np.log(np.maximum(U, 1e-300) / om), -1.0)
        if (np.abs(F) < tol).all():
            break
        lo, hi = np.where(F < 0, m, lo), np.where(F > 0, m, hi)
        db = -chi[:, None] / rho
        dx = np.where(pos, 0.5 * (db + ((b + k) * db + 2 * g / rho) / np.maximum(rt, 1e-12)), 0)
        dU = ((g / (k + x) - chi[:, None]) * dx).sum(1) * l[:, 0]
        new = m - F / (1 + np.maximum(dU, 0) / np.maximum(U, 1e-300))
        bad = (U <= 0) | (new <= lo) | (new >= hi)
        m = np.where(np.abs(F) < tol, m, np.where(bad, np.where(hi < 30, 0.5 * (lo + hi), m + 1.0), new))
    return x.reshape((M,) + kap.shape), m


def nash_admm(c, g, chi, kap, lo, hi, B, d, om, rho=None, iters=500, tol=1e-3, warm=None):
    """Consensus ADMM for max sum om log(u_m(x)-d_m) over {lo<=x<=hi, sum x<=B}.

    Works in units of the mean cell budget; tol is the r.m.s. primal/dual residual in
    those units (1e-3 = 0.1% of an average cell).  Returns allocation, residuals, prices.
    """
    M = len(c); sc = B / lo.size
    rho = rho or 32 / lo.size                 # marginal values per cell shrink with the number of cells
    kap, lo, hi, chi, Bn = kap / sc, lo / sc, hi / sc, chi * sc, B / sc
    z = project(0.5 * (lo + hi) if warm is None else warm[0] / sc, lo, hi, Bn)
    u = np.zeros((M,) + z.shape) if warm is None else warm[1] / rho
    tr, lam = [], None
    for it in range(iters):
        x, lam = agent_prox(c - d, g, chi, kap, z - u, rho, om, lam)    # proposals
        z0, z = z, project((x + u).mean(0), lo, hi, Bn)                 # mediator
        u = u + x - z                                                   # critiques (scaled prices)
        r, s = np.sqrt(((x - z) ** 2).mean()), np.sqrt(((z - z0) ** 2).mean())
        tr.append((r, s))
        if it > 1 and r < tol and s < tol:
            break
        if it % 5 == 4 and it < 100:           # residual balancing, then frozen
            if r > 3 * s: rho *= 2; u /= 2
            elif s > 3 * r: rho /= 2; u *= 2
    return z * sc, np.array(tr), u * rho


def weighted_sum(g, chi, kap, lo, hi, B, w):
    """Central planner: max sum_m w_m u_m(x) (water-filling)."""
    G, X = np.tensordot(w, g, 1), w @ chi
    f = lambda mu: np.clip(G / np.maximum(mu + X, 1e-15) - kap, lo, hi)
    if f(0).sum() <= B:
        return f(0)
    a, b = -30.0, 10.0
    for _ in range(80):
        m = 0.5 * (a + b)
        if f(np.exp(m)).sum() > B: a = m
        else: b = m
    return f(np.exp(b))


class Planner:
    """rule: nash | utilitarian | finance | academic | average | formula"""
    def __init__(self, rule="nash", scale=None, eps=0.5, d0=0.30, dmin=0.10, dmax=0.60, adapt=True,
                 floor=0.4, outer=3, dither=0.0):
        self.rule, self.scale, self.eps = rule, scale, eps
        self.delta, self.dmin, self.dmax, self.adapt = d0, dmin, dmax, adapt
        self.floor, self.outer, self.dither = floor, outer, dither
        self.prev = None; self.iters = []; self.pred_gain = None

    def box(self, o):
        xo = o.formula()
        prev = xo if self.prev is None else self.prev * o.budget / max(self.prev.sum(), 1e-9)
        lo = np.maximum((1 - self.delta) * np.minimum(xo, prev), self.floor * xo)
        return xo, prev, lo, (1 + self.delta) * np.maximum(xo, prev)

    def plan(self, model, o, rng=None):
        xo, prev, lo, hi = self.box(o)
        if self.rule == "formula":
            return xo
        x, M = prev.copy(), len(AGENTS)
        om, warm = np.full(M, 1 / M), None
        for _ in range(self.outer):
            c, g, chi, kap = surrogate(model, o, x)
            s = self.scale
            if self.rule == "nash":
                uo = c + (g * np.log1p(xo / kap)).sum((1, 2)) - chi * xo.sum()
                x, tr, self.price = nash_admm(c / s, g / s[:, None, None], chi / s, kap, lo, hi, o.budget,
                                              uo / s - self.eps, om, warm=warm)
                warm = (x, self.price)        # later rounds start from the last agreement
                self.iters.append(len(tr)); self.trace = tr
            elif self.rule == "utilitarian":
                x = weighted_sum(g, chi, kap, lo, hi, o.budget, om / s)
            elif self.rule == "average":
                x = np.mean([weighted_sum(g, chi, kap, lo, hi, o.budget, np.eye(M)[m]) for m in range(M)], 0)
            else:
                x = weighted_sum(g, chi, kap, lo, hi, o.budget, np.eye(M)[{"academic": 0, "finance": 3}[self.rule]])
        c, g, chi, kap = surrogate(model, o, x)
        uf = lambda a: c + (g * np.log1p(a / kap)).sum((1, 2)) - chi * a.sum()
        self.pred_gain = (uf(x) - uf(xo)) / self.scale
        if rng is not None and self.dither:   # small identifying perturbation, then re-project
            x = project(x * np.exp(rng.normal(0, self.dither, x.shape)), lo, hi, o.budget)
        self.prev = x
        return x

    def learn(self, chi2):
        """Earned autonomy: widen the move limit when forecasts were calibrated, shrink it when not."""
        if self.adapt:
            self.delta = min(self.dmax, 1.25 * self.delta) if chi2 < 3.0 else max(self.dmin, 0.5 * self.delta)
