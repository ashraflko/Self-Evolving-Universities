"""Continual-learning digital twin: regime-memory recursive Bayes (RMRB) and baselines.

Two linear-in-feature heads share one regime posterior:
  * programme head: Gaussian regression of the four next-term stocks;
  * student head:   logistic regression of next-term retention (Laplace).
Only sufficient statistics are kept; no student record survives an update.
"""
import numpy as np

KAP = np.array([1.5, 0.5, 0.7, 0.5])          # scale inside log(1+e/kappa)
FP, FS = 11, 12                               # feature counts


def prog_features(o, x):
    L = np.log1p(o.per_student(x) / KAP)
    return np.c_[np.ones(len(o.n)), o.stocks - 0.6, L - 0.7, (L[:, 3] - 0.7) * (o.stocks[:, 2] - 0.6),
                 (L[:, 2] - 0.7) * (o.rho - 0.95)]


def student_features(o, x):
    L = np.log1p(o.per_student(x) / KAP)[o.prog] - 0.7
    return np.c_[np.ones(len(o.prog)), o.X, o.stocks[o.prog, 0] - 0.6, L[:, 1], L[:, 1] * o.X[:, 3], L[:, 3], L[:, 0]]


def sigm(a):
    return 1 / (1 + np.exp(-np.clip(a, -30, 30)))


def logdet(A):
    return 2 * np.log(np.diag(np.linalg.cholesky(A))).sum()


class Comp:
    """One regime expert: Gaussian posteriors N(M, s2 Lam^-1) and N(w, H^-1)."""
    def __init__(self, M, Lam, w, H, n=0):
        self.M, self.Lam, self.w, self.H, self.n = M.copy(), Lam.copy(), w.copy(), H.copy(), n

    def evidence(self, Phi, Y, Psi, y, s2, newton=5):
        """Log marginal likelihood of a term's batch and the updated posterior."""
        S = np.eye(len(Phi)) + Phi @ np.linalg.solve(self.Lam, Phi.T)
        R = Y - Phi @ self.M
        q = (R * np.linalg.solve(S, R)).sum(0)
        lp = -0.5 * (q / s2 + logdet(S) + len(Phi) * np.log(2 * np.pi * s2)).sum()
        Lam = self.Lam + Phi.T @ Phi
        M = np.linalg.solve(Lam, self.Lam @ self.M + Phi.T @ Y)
        w = self.w.copy()
        for _ in range(newton):
            p = sigm(Psi @ w)
            H = self.H + (Psi * (p * (1 - p))[:, None]).T @ Psi
            step = np.linalg.solve(H, Psi.T @ (y - p) - self.H @ (w - self.w))
            w = w + step
            if np.abs(step).max() < 1e-6:
                break
        a, dw = Psi @ w, w - self.w
        ls = (y * a - np.logaddexp(0, a)).sum() - 0.5 * dw @ self.H @ dw + 0.5 * (logdet(self.H) - logdet(H))
        return lp, ls, Comp(M, Lam, w, H, self.n + 1)

    def decayed(self, lam):
        return Comp(self.M, lam * self.Lam, self.w, lam * self.H, self.n)


class Twin:
    """kind: rmrb | static | cumulative | forget | window | reset | labels"""
    def __init__(self, kind="rmrb", lam=0.95, hazard=0.12, alpha=1.0, temper=0.5, tau=0.5, window=6, Kmax=10, evid="both"):
        self.kind, self.lam, self.hazard, self.alpha = kind, lam, hazard, alpha
        self.temper, self.tau, self.W, self.Kmax = temper, tau, window, Kmax
        self.evid = evid
        self.log = []

    # -- priors --------------------------------------------------------------
    def _fresh(self):
        """New-regime prior: centred on the library mean, variance tau^2."""
        M = np.mean([c.M for c in self.C], 0)
        w = np.mean([c.w for c in self.C], 0)
        return Comp(M, np.eye(FP) * self.s2bar / self.tau_p ** 2, w, np.eye(FS) / self.tau ** 2)

    def pretrain(self, hist):
        self.tau_p = 0.3
        Phi = np.vstack([h[0] for h in hist]); Y = np.vstack([h[1] for h in hist])
        A = Phi.T @ Phi + 1e-2 * np.eye(FP)
        M = np.linalg.solve(A, Phi.T @ Y)
        self.s2 = ((Y - Phi @ M) ** 2).sum(0) / (len(Y) - FP)
        self.s2bar = self.s2.mean()
        c = Comp(np.zeros((FP, 4)), np.eye(FP) * 1e-2, np.zeros(FS), np.eye(FS) * 0.25)
        self.buf = []
        for h in hist:
            c = c.evidence(*h, self.s2)[2]
            self.buf.append(h)
        self.C, self.pi, self.cur = [c], np.ones(1), 0
        self.labels = {0: 0}
        self.ysd = Y.std(0)
        return self

    # -- one self-evolution step --------------------------------------------
    def update(self, batch, label=None):
        k, C = self.kind, self.C
        if k == "static":
            return
        if k == "cumulative":
            C[0] = C[0].evidence(*batch, self.s2)[2]; return
        if k == "forget":
            C[0] = C[0].decayed(self.lam).evidence(*batch, self.s2)[2]; return
        if k == "window":
            self.buf = (self.buf + [batch])[-self.W:]
            c = Comp(np.zeros((FP, 4)), np.eye(FP) * self.s2bar / 1.0, np.zeros(FS), np.eye(FS) * 0.25)
            for b in self.buf:
                c = c.evidence(*b, self.s2)[2]
            C[0] = c; return
        if k == "labels":                     # oracle: true regime label supplied
            if label not in self.labels:
                C.append(self._fresh()); self.labels[label] = len(C) - 1
            j = self.labels[label]
            C[j] = C[j].decayed(self.lam).evidence(*batch, self.s2)[2]
            self.pi = np.eye(len(C))[j]; self.cur = j
            return
        # rmrb / reset: Bayesian filtering over stored regimes + one new regime
        cand = [c.decayed(self.lam) if j == self.cur else c for j, c in enumerate(C)] + [self._fresh()]
        ev = [c.evidence(*batch, self.s2) for c in cand]
        ll = np.array([{"both": e[0] + e[1], "prog": e[0], "student": e[1]}[self.evid] for e in ev])
        K = len(C)
        cnt = np.array([c.n for c in C], float)
        pr = np.zeros(K + 1)
        for j in range(K):                    # sticky CRP transition
            oth = cnt.copy(); oth[j] = 0
            q = np.r_[oth, self.alpha] / (oth.sum() + self.alpha)
            pr += self.pi[j] * ((1 - self.hazard) * np.eye(K + 1)[j] + self.hazard * q)
        lp = np.log(pr + 1e-300) + self.temper * ll
        post = np.exp(lp - lp.max()); post /= post.sum()
        j = int(post.argmax())
        self.log.append((j == K, j, post.max()))
        if k == "reset":                      # ablation: no library, a new regime replaces the old
            self.C = [ev[j][2]]; self.pi = np.ones(1); self.cur = 0
            return
        if j == K:
            C.append(ev[K][2]); self.pi = post
            if len(C) > self.Kmax:
                d = int(np.argmin([c.n for c in C[:-1]])); C.pop(d)
                self.pi = np.delete(self.pi, d); self.pi /= self.pi.sum()
            self.cur = len(C) - 1
        else:
            C[j] = ev[j][2]; self.cur = j
            self.pi = post[:K] / post[:K].sum()

    # -- prediction ----------------------------------------------------------
    def coef(self):
        return sum(p * c.M for p, c in zip(self.pi, self.C)), sum(p * c.w for p, c in zip(self.pi, self.C))

    def predict(self, Phi, Psi):
        M, w = self.coef()
        return Phi @ M, sigm(Psi @ w)

    def response(self, o, x):
        """Outcomes at x and d(outcome)/d log(1+e/kappa): the concave surrogate for planning."""
        M, w = self.coef()
        P = len(o.n)
        s1 = prog_features(o, x) @ M
        G = np.zeros((P, 4, 4))               # programme, stock, channel
        for c in range(4):
            G[:, :, c] = M[5 + c]
        G[:, :, 3] += np.outer(o.stocks[:, 2] - 0.6, M[9])
        G[:, :, 2] += np.outer(o.rho - 0.95, M[10])
        p = sigm(student_features(o, x) @ w)
        v, d = p * (1 - p), o.X[:, 3]
        dS = v * (w[8] + w[9] * d)
        bc = lambda a: np.bincount(o.prog, a, P)
        ret = bc(p); gR = np.c_[bc(v) * w[11], bc(dS), np.zeros(P), bc(v) * w[10]]
        rd = bc(p * d); gD = np.c_[bc(v * d) * w[11], bc(dS * d), np.zeros(P), bc(v * d) * w[10]]
        nd = max(d.sum(), 1)
        return s1, np.maximum(G, 0), ret, np.maximum(gR, 0), rd.sum() / nd, np.maximum(gD, 0) / nd


class TrueModel:
    """Reference planner input: exact local responses of the simulator (not available in practice)."""
    kind = "truth"

    def __init__(self, sim):
        self.sim = sim

    def update(self, *a, **k):
        pass

    def response(self, o, x):
        P, h = len(o.n), 1e-4
        kap = (o.n * o.cost)[:, None] * KAP
        d = o.X[:, 3]; nd = max(d.sum(), 1)

        def f(x):
            s1, a = self.sim.targets(x, o); p = sigm(a)
            return s1, np.bincount(o.prog, p, P), np.bincount(o.prog, p * d, P) / nd
        s1, ret, rd = f(x)
        G, gR, gD = np.zeros((P, 4, 4)), np.zeros((P, 4)), np.zeros((P, 4))
        for c in range(4):
            dx = np.zeros((P, 4)); dx[:, c] = h * (x[:, c] + kap[:, c])
            a, b, e = f(x + dx)
            G[:, :, c], gR[:, c], gD[:, c] = (a - s1) / h, (b - ret) / h, (e - rd) / h
        G, gR, gD = np.maximum(G, 0), np.maximum(gR, 0), np.maximum(gD, 0)
        return s1, G, ret, gR, rd.sum(), gD
