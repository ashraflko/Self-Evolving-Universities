"""Hyper-parameter grid for every twin, on development seeds only."""
from common import *
G = [(k, dict(lam=l)) for k in ("rmrb", "reset", "forget") for l in (0.5, 0.7, 0.8, 0.9, 0.95, 1.0)]
G += [("window", dict(window=w)) for w in (2, 4, 6, 8, 12, 16)]
G += [("rmrb", d) for d in (dict(temper=0.1), dict(temper=1.0), dict(tau=0.25), dict(tau=1.0))]
if __name__ == "__main__":
    R = pmap([(f"{k} {d}", s, k, "nash", d, {}, {}) for k, d in G for s in DEV])
    t = pd.DataFrame(R).groupby("tag", sort=False).welfare.agg(["mean", "std"]).round(3)
    t.to_csv(res("tuning.csv")); print(t)
