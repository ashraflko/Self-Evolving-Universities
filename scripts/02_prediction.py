"""Experiment 1: prequential prediction on an identical logged stream."""
from common import *
from sklearn.metrics import roc_auc_score, adjusted_rand_score
from seu.sim import UniSim
from seu.loop import history, jitter
from seu.twin import Twin, prog_features, student_features
from seu.mlp import MLP

TW = ["static", "cumulative", "forget", "window", "reset", "rmrb", "labels"]
ML = {"finetune": dict(lr=1e-3), "ewc": dict(lr=1e-3, ewc=0.1), "replay": dict(lr=1e-3)}


def nll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()


def one(a):
    seed, ml, tws = a
    sim = UniSim(seed); o, hist, _, _ = history(sim); rng = np.random.default_rng([seed, 13])
    M = {k: Twin(k, **BEST.get(k, {})).pretrain(hist) for k in tws}
    M |= {k: MLP(k.split("|")[0], seed, **v).pretrain(hist) for k, v in ml.items()}
    z = sim.z[sim.T0 - 1:]; seen, since, visit, rows, path = {0}, 99, "none", [], []
    for t in range(sim.T):
        if z[t + 1] != z[t]:
            visit = "return" if z[t + 1] in seen else "first"; since = 0; seen.add(int(z[t + 1]))
        x = jitter(o, rng); out = sim.step(x)
        Phi, Psi, y, S = prog_features(o, x), student_features(o, x), out["y"], out["stocks"]
        e0 = nll(y, out["exp_p"])
        for k, m in M.items():
            if isinstance(m, MLP):
                p, nr = m.forward(Psi)[1], np.nan; m.update(Psi, y)
            else:
                q, p = m.predict(Phi, Psi); nr = np.sqrt(((S - q) ** 2).mean(0)).mean()
                m.update((Phi, S, Psi, y), label=int(z[t + 1]))
            rows.append(dict(seed=seed, term=t, model=k, visit=visit, since=since, regime=int(z[t + 1]),
                             logloss=nll(y, p), excess=nll(y, p) - e0, auc=roc_auc_score(y, p), rmse=nr))
        if "rmrb" in M: path.append(M["rmrb"].cur)
        since += 1; o = sim.observe()
    d = {}
    if path:

        # switch detected in the very term in which it occurs?
        mv = np.r_[path[0] != 0, np.diff(path) != 0]; tr = z[1:] != z[:-1]
        d = dict(seed=seed, ari=adjusted_rand_score(z[1:], path), true_regimes=len(set(z.tolist())), experts=len(M["rmrb"].C),
                 switches=int(tr.sum()), detected_same_term=int((tr & mv).sum()), false_moves=int((~tr & mv).sum()))
    return rows, d


if __name__ == "__main__":
    if "--tune" in sys.argv:
        g = {f"{k}|lr{l}|c{c}": dict(lr=l, **({"ewc": c} if k == "ewc" else {}))
             for k in ML for l in (3e-4, 1e-3, 3e-3) for c in ((0.1, 1.0, 10.0) if k == "ewc" else (0,))}
        with Pool() as p: R = p.map(one, [(s, g, []) for s in DEV], chunksize=1)
        t = pd.DataFrame(sum([r[0] for r in R], [])).groupby("model").excess.mean().round(5)
        t.to_csv(res("tuning_neural.csv")); print(t); sys.exit()
    with Pool() as p: R = p.map(one, [(s, ML, TW) for s in TEST], chunksize=1)
    D = pd.DataFrame(sum([r[0] for r in R], [])); D.round(6).to_csv(res("prediction_terms.csv.gz"), index=False)
    I = pd.DataFrame([r[1] for r in R]); I.to_csv(res("regime_identification.csv"), index=False)
    print(D.groupby("model")[["excess", "auc", "rmse"]].mean().round(4)); print(I.mean().round(3))
    print(D[D.since < 3].pivot_table(index="model", columns=["visit", "since"], values=["excess", "rmse"]).round(4).to_string())
