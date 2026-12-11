"""Experiments 2-4: twins, coordination rules and ablations in closed loop."""
from common import *
J = [("twin", s, k, "nash", {}, {}, {}) for k in ["static", "cumulative", "forget", "window", "reset", "rmrb", "labels", "truth"] for s in TEST]
J += [("rule", s, k, r, {}, {}, {}) for k in ["rmrb", "truth"] for r in ["utilitarian", "average", "finance", "academic"] for s in TEST]
AB = {"fixed move limit 0.3": ({}, dict(adapt=False)), "fixed move limit 0.6": ({}, dict(adapt=False, d0=0.6)),
      "programme evidence only": (dict(evid="prog"), {}), "student evidence only": (dict(evid="student"), {}),
      "no forgetting": (dict(lam=1.0), {}), "with 10% exploration": ({}, dict(dither=0.10)),
      "eps 0.1": ({}, dict(eps=0.1)), "eps 2": ({}, dict(eps=2.0))}
J += [(f"ablation: {n}", s, "rmrb", "nash", a, b, {}) for n, (a, b) in AB.items() for s in TEST]
J += [(f"unsafe: fixed 0.6", s, k, "nash", {}, dict(adapt=False, d0=0.6), {}) for k in ["static", "cumulative"] for s in TEST]
if __name__ == "__main__":
    D = pd.DataFrame(pmap(J)); D.round(5).to_csv(res("closed_loop.csv"), index=False)
    print(D.groupby(["tag", "twin", "rule"], sort=False)[COLS + ["welfare", "worst_agent", "worst_term", "move_limit", "K", "admm_iters", "pred_concession"]].mean().round(2).to_string())
    # illustration: the seed whose RMRB-minus-reset advantage is the (lower) median of the 30
    W = D[D.tag == "twin"].pivot(index="seed", columns="twin", values="welfare")
    seed = int((W["rmrb"] - W["reset"]).sort_values().index[14]); T = []
    for k in ["static", "reset", "rmrb", "truth"]:
        _, w, r = job(("traj", seed, k, "nash", {}, {}, {}))
        T.append(pd.DataFrame(dict(seed=seed, term=range(len(w)), twin=k, regime=r["z"], welfare=w, teaching=r["X"][:, 0], support=r["X"][:, 1],
                                   research=r["X"][:, 2], digital=r["X"][:, 3], expert=r["cur"] if len(r["cur"]) else -1)))
    pd.concat(T).round(5).to_csv(res("trajectory.csv"), index=False); print("illustration seed", seed)
