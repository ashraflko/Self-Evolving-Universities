"""Neural baselines for the student head: fine-tuning, online EWC, experience replay."""
import numpy as np
from .twin import sigm


class MLP:
    def __init__(self, kind="finetune", seed=0, d=12, h=32, lr=3e-3, epochs=5, ewc=100.0, buf=2000, wd=1e-4):
        g = self.g = np.random.default_rng([seed, 21])
        self.kind, self.lr, self.epochs, self.ewc, self.cap, self.wd = kind, lr, epochs, ewc, buf, wd
        self.p = [g.normal(0, d ** -0.5, (d, h)), np.zeros(h), g.normal(0, h ** -0.5, h), np.zeros(1)]
        self.m = [0 * a for a in self.p]; self.v = [0 * a for a in self.p]; self.k = 0
        self.F = [0 * a for a in self.p]; self.p0 = [a.copy() for a in self.p]
        self.bX, self.by, self.seen = np.zeros((0, d)), np.zeros(0), 0

    def forward(self, X):
        H = np.tanh(X @ self.p[0] + self.p[1])
        return H, sigm(H @ self.p[2] + self.p[3])

    def grads(self, X, y):
        H, q = self.forward(X); e = (q - y) / len(y)
        D = np.outer(e, self.p[2]) * (1 - H ** 2)
        return [X.T @ D, D.sum(0), H.T @ e, np.array([e.sum()])]

    def fit(self, X, y, epochs):
        for _ in range(epochs):
            for idx in np.array_split(self.g.permutation(len(y)), max(1, len(y) // 64)):
                Xb, yb = X[idx], y[idx]
                if self.kind == "replay" and len(self.by):
                    j = self.g.integers(0, len(self.by), len(idx))
                    Xb, yb = np.r_[Xb, self.bX[j]], np.r_[yb, self.by[j]]
                G = self.grads(Xb, yb); self.k += 1
                for i, a in enumerate(G):
                    a = a + self.wd * self.p[i]
                    if self.kind == "ewc":
                        a = a + self.ewc * self.F[i] * (self.p[i] - self.p0[i])
                    self.m[i] = 0.9 * self.m[i] + 0.1 * a; self.v[i] = 0.999 * self.v[i] + 0.001 * a * a
                    self.p[i] = self.p[i] - self.lr * (self.m[i] / (1 - 0.9 ** self.k)) / (
                        np.sqrt(self.v[i] / (1 - 0.999 ** self.k)) + 1e-8)

    def after(self, X, y):
        if self.kind == "ewc":                # diagonal empirical Fisher, online accumulation
            H, q = self.forward(X); e = (q - y)[:, None]
            D = e * self.p[2] * (1 - H ** 2)
            f = [(X ** 2).T @ (D ** 2) / len(y), (D ** 2).mean(0), ((H * e) ** 2).mean(0), (e ** 2).mean(0)]
            self.F = [0.9 * a + b for a, b in zip(self.F, f)]; self.p0 = [a.copy() for a in self.p]
        if self.kind == "replay":             # reservoir sampling: keeps raw student records
            for x, t in zip(X, y):
                self.seen += 1
                if len(self.by) < self.cap:
                    self.bX, self.by = np.r_[self.bX, x[None]], np.r_[self.by, t]
                elif (j := self.g.integers(self.seen)) < self.cap:
                    self.bX[j], self.by[j] = x, t

    def pretrain(self, hist):
        X, y = np.vstack([h[2] for h in hist]), np.concatenate([h[3] for h in hist])
        self.fit(X, y, 15); self.after(X, y); return self

    def update(self, X, y):
        self.fit(X, y, self.epochs); self.after(X, y)
