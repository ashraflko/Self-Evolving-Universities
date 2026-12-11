"""UniSim: a synthetic university with hidden, recurring operating regimes.

The response functions are saturating Hill curves with interactions and slowly
drifting programme effects.  The twin (twin.py) never sees the regime labels,
the Hill curves or these constants; it fits a different functional form.
"""
from dataclasses import dataclass
import numpy as np

CHANNELS = ["teaching", "support", "research", "digital"]
STOCKS = ["quality", "research", "digital", "wellbeing"]
STUDENT_COLS = ["preparation", "engagement", "work_hours", "disadvantaged", "first_year", "lms_activity"]
REGIMES = ["stable", "digital shift", "cost-of-living", "AI disruption"]
MIX = np.array([0.50, 0.15, 0.20, 0.15])      # channel mix of the funding formula
HK = np.array([1.5, 0.5, 0.7, 0.5])           # Hill half-saturation, per-student units

# regime-specific parameters -------------------------------------------------
#            q: teach, digital | r: research, digital | d: digital | w: teach, support | gS  gD  gT
RESP = np.array([
    [0.95, 0.20,  0.95, 0.10,  0.85,  0.60, 0.25,  1.0, 0.2, 0.5],
    [0.40, 0.95,  0.75, 0.25,  1.00,  0.35, 0.45,  0.8, 1.6, 0.1],
    [0.65, 0.30,  0.80, 0.10,  0.80,  0.30, 0.75,  2.8, 0.2, 0.2],
    [0.45, 0.70,  0.35, 0.85,  0.95,  0.55, 0.30,  1.2, 0.9, 0.7]])
#            intercept, prep, engage, work, disadv, first-year, lms
BETA = np.array([
    [ 1.10, 0.60, 0.50, -0.25, -0.35, -0.30, 0.10],
    [ 0.60, 0.30, 0.35, -0.20, -0.60, -0.55, 0.85],
    [ 0.35, 0.40, 0.30, -0.85, -0.80, -0.30, 0.15],
    [ 0.80, 0.15, 0.95, -0.25, -0.35, -0.10, -0.40]])
INTAKE = np.array([1.00, 0.95, 0.88, 0.94])   # demand multiplier
FUND = np.array([1.00, 0.97, 0.90, 0.96])     # budget multiplier


def hill(e, k=HK):
    return e / (e + k)


def make_schedule(rng, T, dwell=(6, 10), K=4, mode="recurrent"):
    """Hidden regime path z_1..z_T.  'recurrent' revisits regimes; 'stationary' never leaves 0."""
    z, cur = [], 0
    if mode == "stationary":
        return np.zeros(T, int)
    if mode == "novel":                       # every segment is a regime not seen before
        n = 0
        while len(z) < T:
            n += 1
            z += [n] * int(rng.integers(dwell[0], dwell[1] + 1))
        return np.array(z[:T])
    while len(z) < T:
        cur = int(rng.choice([k for k in range(K) if k != cur]))
        z += [cur] * int(rng.integers(dwell[0], dwell[1] + 1))
    return np.array(z[:T])


@dataclass
class Obs:
    """What the institution can see at the start of a term."""
    t: int
    n: np.ndarray          # (P,) enrolment
    stocks: np.ndarray     # (P,4) quality, research, digital, wellbeing
    cost: np.ndarray       # (P,) field cost weight
    rho: np.ndarray        # (P,) research intensity
    budget: float
    X: np.ndarray          # (N,6) student covariates
    prog: np.ndarray       # (N,) programme of each student

    def formula(self):
        """Headcount- and cost-weighted formula funding (the status quo)."""
        w = self.n * self.cost
        return self.budget * np.outer(w / w.sum(), MIX)

    def per_student(self, x):
        return x / (self.n * self.cost)[:, None]


class UniSim:
    def __init__(self, seed, P=8, T=60, T0=18, severity=1.0, mode="recurrent", dwell=(6, 10),
                 noise=1.0, drift=0.01, n_mean=250):
        self.seed, self.P, self.T, self.T0 = seed, P, T, T0
        self.noise, self.drift = noise, drift
        g = np.random.default_rng([seed, 999])
        self.z = np.r_[np.zeros(T0, int), make_schedule(g, T, dwell, mode=mode)]
        resp, beta, intake, fund = RESP.copy(), BETA.copy(), INTAKE.copy(), FUND.copy()
        if mode == "novel":                   # random convex mixtures => unseen regimes
            m = self.z.max()
            w = g.dirichlet(np.full(4, 0.35), size=m)
            resp, beta = np.r_[resp[:1], w @ RESP], np.r_[beta[:1], w @ BETA]
            intake, fund = np.r_[1.0, w @ INTAKE], np.r_[1.0, w @ FUND]
        s = severity                          # 0 = all regimes equal the stable one
        self.resp = resp[0] + s * (resp - resp[0])
        self.beta = beta[0] + s * (beta - beta[0])
        self.intake = 1 + s * (intake - 1)
        self.fund = 1 + s * (fund - 1)
        self.cost = g.uniform(0.8, 1.3, P)
        self.rho = g.uniform(0.6, 1.3, P)
        self.dis = g.uniform(0.15, 0.5, P)
        self.base = n_mean * g.uniform(0.6, 1.4, P)
        # slowly drifting parameters and programme effects (common to every policy)
        TT = T0 + T
        self.walk = np.cumsum(g.normal(0, drift, (TT, 10)), 0)
        self.walk_b = np.cumsum(g.normal(0, 2 * drift, (TT, 7)), 0)
        self.eff = np.cumsum(g.normal(0, drift / 2, (TT, P, 4)), 0)
        self.reset()

    def reset(self):
        self.t = 0
        self.n = self.base.copy()
        self.s = np.tile([0.65, 0.60, 0.50, 0.60], (self.P, 1))
        self.N0 = self.base.sum()
        self.W0 = (self.base * self.cost).sum()
        return self.observe()

    def observe(self):
        g = np.random.default_rng([self.seed, self.t, 1])
        n = np.maximum(self.n.round().astype(int), 20)
        self.n = n.astype(float)
        prog = np.repeat(np.arange(self.P), n)
        N = len(prog)
        dis = (g.random(N) < self.dis[prog]).astype(float)
        eng = g.normal(0, 1, N)
        X = np.c_[g.normal(0, 1, N) - 0.4 * dis, eng, g.normal(0, 1, N) + 0.4 * dis, dis,
                  (g.random(N) < 0.35).astype(float), 0.5 * eng + g.normal(0, 0.87, N)]
        z = self.z[min(self.t, len(self.z) - 1)]
        B = 4.0 * self.W0 * self.fund[z] * (0.85 * n.sum() / self.N0 + 0.15 * self.s[:, 1].mean() / 0.6)
        self.obs = Obs(self.t, self.n.copy(), self.s.copy(), self.cost, self.rho, B, X, prog)
        return self.obs

    # -- ground truth --------------------------------------------------------
    def targets(self, x, o=None):
        """Expected next stocks (P,4) and per-student retention logits under allocation x."""
        o = o or self.obs
        th = self.resp[self.z[self.t]] + self.walk[self.t]
        h = hill(o.per_student(x))
        dig = 0.5 + 0.8 * o.stocks[:, 2]
        tgt = np.c_[0.10 + th[0] * h[:, 0] + th[1] * h[:, 3] * dig + 0.10 * o.stocks[:, 3],
                    0.08 + (th[2] * h[:, 2] + th[3] * h[:, 3]) * o.rho,
                    0.10 + th[4] * h[:, 3],
                    0.10 + th[5] * h[:, 0] + th[6] * h[:, 1]] + self.eff[self.t]
        s1 = o.stocks + 0.35 * (tgt - o.stocks)
        b = self.beta[self.z[self.t]] + self.walk_b[self.t]
        p = o.prog
        logit = (b[0] + o.X @ b[1:] + th[7] * (h[p, 1] - 0.5) * (1 + 0.8 * o.X[:, 3])
                 + th[8] * (h[p, 3] - 0.5) + th[9] * (h[p, 0] - 0.5) + 0.8 * (o.stocks[p, 0] - 0.6) + 0.7)
        return s1, logit

    def step(self, x):
        o, g = self.obs, np.random.default_rng([self.seed, self.t, 2])
        s1, logit = self.targets(x)
        pr = 1 / (1 + np.exp(-logit))
        y = (g.random(len(pr)) < pr).astype(float)
        s_obs = s1 + g.normal(0, 0.015 * self.noise, s1.shape)
        ret = np.bincount(o.prog, y, self.P) / o.n
        z = self.z[self.t]
        new = 0.30 * self.base * self.intake[z] * np.exp(0.5 * (s_obs[:, 0] - 0.65) + g.normal(0, 0.04, self.P))
        self.n = o.n * ret * 0.88 + new       # 12% graduate each term
        self.s = s_obs
        out = dict(y=y, stocks=s_obs, exp_stocks=s1, exp_p=pr)
        self.t += 1
        return out
