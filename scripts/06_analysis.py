"""Summary statistics for the paper: means, bootstrap CIs, paired Wilcoxon tests with Holm correction."""
from common import *
import json
from scipy.stats import wilcoxon
rng = np.random.default_rng(0)


def ci(x, B=10000):
    x = np.asarray(x); m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def holm(p):
    p = np.array(p); o = np.argsort(p); adj = np.empty_like(p); run_ = 0
    for i, k in enumerate(o):
        run_ = max(run_, min(1, (len(p) - i) * p[k])); adj[k] = run_
    return adj


def compare(ref, others):
    """others: {name: series by seed}; returns difference ref-other, CI, Holm p, wins."""
    rows = []
    for n, v in others.items():
        d = ref - v.loc[ref.index]; m, l, h = ci(d)
        rows.append(dict(name=n, mean=v.mean(), sd=v.std(), diff=m, lo=l, hi=h, p=wilcoxon(d).pvalue, wins=int((d > 0).sum())))
    r = pd.DataFrame(rows); r["p_holm"] = holm(r.p); return r


out = {}
P = pd.read_csv(res("prediction_terms.csv.gz")); S = P.groupby(["model", "seed"])
E, A, R = S.excess.mean().unstack(0), S.auc.mean().unstack(0), S.rmse.mean().unstack(0)
t = compare(E["rmrb"], {k: E[k] for k in E if k != "rmrb"}); t.to_csv(res("table_student_head.csv"), index=False); print(t.round(5).to_string())
t = compare(R["rmrb"], {k: R[k] for k in ["static", "cumulative", "forget", "window", "reset", "labels"]}); t.to_csv(res("table_programme_head.csv"), index=False); print(t.round(5).to_string())
ret = P[(P.visit == "return") & (P.since == 1)].groupby(["model", "seed"])[["rmse", "excess"]].mean()
rr = ret.rmse.unstack(0); t = compare(rr["rmrb"], {"reset": rr["reset"]}); print("return visit, term 2, RMSE", t.round(5).to_string())
t.to_csv(res("table_return_visit.csv"), index=False)
C = pd.read_csv(res("closed_loop.csv"))
T = C[C.tag == "twin"].pivot(index="seed", columns="twin", values="welfare")
t = compare(T["rmrb"], {k: T[k] for k in ["static", "cumulative", "forget", "window", "reset", "labels", "truth"]})
t["attained"] = t["mean"] / T["truth"].mean(); t.to_csv(res("table_twins.csv"), index=False); print(t.round(4).to_string())
out["attained_rmrb"] = T["rmrb"].mean() / T["truth"].mean(); out["rmrb"] = ci(T["rmrb"]); out["sd_rmrb"] = T["rmrb"].std()
ref = C[(C.tag == "twin") & (C.twin == "rmrb")].set_index("seed")
for m in ["welfare", "worst_agent"]:
    q = C[(C.tag == "rule") & (C.twin == "rmrb")]
    t = compare(ref[m], {k: g.set_index("seed")[m] for k, g in q.groupby("rule", sort=False)}); t.to_csv(res(f"table_rules_{m}.csv"), index=False); print(m, t.round(4).to_string())
tr = C[(C.tag == "twin") & (C.twin == "truth")].set_index("seed"); q = C[(C.tag == "rule") & (C.twin == "truth") & (C.rule == "utilitarian")].set_index("seed")
for m in ["welfare", "worst_agent"]: print("true model, nash vs utilitarian", m, compare(tr[m], {"util": q[m]}).round(4).to_string())
q = C[C.tag.str.startswith("ablation")]
t = compare(ref.welfare, {k: g.set_index("seed").welfare for k, g in q.groupby("tag", sort=False)}); t.to_csv(res("table_ablation.csv"), index=False); print(t.round(4).to_string())
if os.path.exists(res("robustness.csv")):
    B = pd.read_csv(res("robustness.csv")); rows = []
    for w, g in B.groupby("tag", sort=False):
        W = g.pivot(index="seed", columns="twin", values="welfare")
        for k in ["reset", "static"]:
            d = W["rmrb"] - W[k]; m, l, h = ci(d)
            rows.append(dict(world=w, versus=k, rmrb=W["rmrb"].mean(), other=W[k].mean(), forget=W["forget"].mean(), window=W["window"].mean(), truth=W["truth"].mean(), diff=m, lo=l, hi=h, p=wilcoxon(d).pvalue if d.abs().max() > 0 else 1.0, wins=int((d > 0).sum())))
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p); t.to_csv(res("table_robustness.csv"), index=False); print(t.round(3).to_string())
I = pd.read_csv(res("regime_identification.csv")); out["id"] = I.sum(numeric_only=True).to_dict(); out["ari"] = I.ari.mean()
json.dump(out, open(res("summary.json"), "w"), indent=1, default=float); print(json.dumps(out, default=float))
