"""Experiment 5: worlds that favour and worlds that do not favour a regime memory."""
from common import *
W = {"reference": {}, "stationary": dict(mode="stationary"), "never-repeating": dict(mode="novel"),
     "severity 0.5": dict(severity=0.5), "severity 1.3": dict(severity=1.3), "short dwell (3-5)": dict(dwell=(3, 5)),
     "long dwell (14-18)": dict(dwell=(14, 18)), "noise x3": dict(noise=3.0), "drift x3": dict(drift=0.03), "small cohorts (60)": dict(n_mean=60)}
if __name__ == "__main__":
    D = pd.DataFrame(pmap([(w, s, k, "nash", {}, {}, sk) for w, sk in W.items() for k in ["static", "forget", "window", "reset", "rmrb", "truth"] for s in TEST]))
    D.round(5).to_csv(res("robustness.csv"), index=False)
    print(D.pivot_table(index="tag", columns="twin", values="welfare", sort=False).round(2).to_string())
