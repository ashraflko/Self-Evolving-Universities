"""Closed loop: observe -> deliberate -> act -> measure -> evolve."""
import numpy as np
from .sim import UniSim
from .twin import Twin, TrueModel, prog_features, student_features
from .agents import Planner, utilities, AGENTS


def jitter(o, rng, sd=0.25):
    x = o.formula() * np.exp(rng.normal(0, sd, (len(o.n), 4)))
    return x * o.budget / x.sum()


def score(o, x, out):
    """Realised stakeholder indices, using expected outcomes to remove Bernoulli noise."""
    d, p = o.X[:, 3], out["exp_p"]
    return utilities(o.n, out["exp_stocks"], np.bincount(o.prog, p, len(o.n)), (p * d).sum() / d.sum(), x.sum())


def history(sim):
    """T0 terms of logged operation in the stable regime with varied allocations."""
    rng = np.random.default_rng([sim.seed, 7])
    o, hist, U = sim.reset(), [], []
    for _ in range(sim.T0):
        x = jitter(o, rng)
        out = sim.step(x)
        hist.append((prog_features(o, x), out["stocks"], student_features(o, x), out["y"]))
        U.append(score(o, x, out))
        o = sim.observe()
    U = np.array(U)
    return o, hist, U.mean(0), U.std(0, ddof=1)


SCALE = np.array([0.02, 0.02, 0.02, 0.02, 0.02])   # one "point" = 0.02 on every index


def run(seed, twin="rmrb", rule="nash", twin_kw=None, plan_kw=None, **sim_kw):
    sim = UniSim(seed, **sim_kw)
    o, hist, _, _ = history(sim)
    model = TrueModel(sim) if twin == "truth" else Twin(twin, **(twin_kw or {})).pretrain(hist)
    pk = dict(scale=SCALE); pk.update(plan_kw or {})
    if twin == "truth":                       # the reference needs no earned autonomy
        pk.update(dither=0.0, adapt=False, d0=0.60)
    pl = Planner(rule, **pk)
    rng = np.random.default_rng([seed, 11])
    rec = dict(U=[], delta=[], K=[], gain=[], err=[], X=[], cur=[])
    for t in range(sim.T):
        x = pl.plan(model, o, rng)
        out = sim.step(x)
        rec["U"].append(score(o, x, out)); rec["delta"].append(pl.delta)
        rec["X"].append(x.sum(0) / x.sum()); rec["gain"].append(pl.pred_gain)
        if twin != "truth" and rule != "formula":
            b = (prog_features(o, x), out["stocks"], student_features(o, x), out["y"])
            e = ((b[1] - model.predict(b[0], b[2])[0]) ** 2).mean(0) / model.s2
            rec["err"].append(e.mean())
            model.update(b, label=int(sim.z[sim.t - 1]))
            pl.learn(e.mean())
            rec["K"].append(len(model.C)); rec["cur"].append(model.cur)
        o = sim.observe()
    r = {k: np.array(v) if k != "gain" else v for k, v in rec.items()}
    r["z"] = sim.z[sim.T0:]; r["iters"] = pl.iters; r["log"] = getattr(model, "log", [])
    return r
