import os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from multiprocessing import Pool
import numpy as np, pandas as pd
from seu.loop import run, SCALE
from seu.agents import AGENTS

TEST = range(0, 30)             # evaluation seeds
DEV = range(1000, 1010)         # tuning seeds, never reported as results
# selected by scripts/01_tune.py on the development seeds
BEST = dict(rmrb=dict(lam=0.95), labels=dict(lam=0.95), reset=dict(lam=0.9), forget=dict(lam=0.5), window=dict(window=6))
COLS = [f"gain_{a}" for a in ["academic", "success", "research", "finance", "equity"]]


def res(name):
    return os.path.join(ROOT, "results", name)


def job(a):
    """One closed-loop run, scored in points (0.02 index units) over formula funding on the same seed."""
    tag, seed, twin, rule, tk, pk, sk = a
    base = run(seed, "static", "formula", **sk)["U"]
    r = run(seed, twin, rule, {**BEST.get(twin, {}), **tk}, pk, **sk)
    g = (r["U"] - base) / SCALE
    pg = np.array([x for x in r["gain"] if x is not None])
    return dict(tag=tag, seed=seed, twin=twin, rule=rule, **dict(zip(COLS, g.mean(0))), welfare=g.mean(),
                worst_agent=g.mean(0).min(), worst_term=g.mean(1).min(), move_limit=r["delta"].mean(),
                K=r["K"][-1] if len(r["K"]) else np.nan, admm_iters=np.mean(r["iters"]) if r["iters"] else np.nan,
                pred_concession=pg.min() if len(pg) else np.nan), g.mean(1), r


def pmap(jobs, keep=False):
    with Pool() as p:
        out = p.map(_row if not keep else job, jobs, chunksize=1)
    return out


def _row(a):
    return job(a)[0]
