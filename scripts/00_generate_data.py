"""Write the logged (open-loop) synthetic data sets used in Experiment 1."""
from common import *
from seu.sim import UniSim, CHANNELS, STOCKS, STUDENT_COLS, REGIMES
from seu.loop import jitter

full = "--all-students" in sys.argv        # default: student records for seed 0 only (size)
prog = []
for seed in TEST:
    sim = UniSim(seed); o = sim.reset(); rng = np.random.default_rng([seed, 7]); stu = []
    for t in range(sim.T0 + sim.T):
        x = jitter(o, rng); out = sim.step(x)
        d = pd.DataFrame(dict(seed=seed, term=t, phase="history" if t < sim.T0 else "evaluation", regime=REGIMES[sim.z[t]],
                              programme=range(sim.P), enrolment=o.n.astype(int), cost_weight=o.cost, research_intensity=o.rho))
        for j, c in enumerate(CHANNELS): d[f"spend_{c}"] = x[:, j]
        for j, c in enumerate(STOCKS): d[c] = o.stocks[:, j]
        for j, c in enumerate(STOCKS): d[f"next_{c}"] = out["stocks"][:, j]
        d["retained"] = np.bincount(o.prog, out["y"], sim.P).astype(int)
        prog.append(d)
        if seed == 0 or full:
            s = pd.DataFrame(o.X, columns=STUDENT_COLS); s.insert(0, "programme", o.prog); s.insert(0, "term", t)
            s["retained"] = out["y"].astype(int); stu.append(s)
        o = sim.observe()
    if stu:
        s = pd.concat(stu)
        for c in ["disadvantaged", "first_year"]: s[c] = s[c].astype(int)
        s.round(4).to_csv(os.path.join(ROOT, "data", f"students_seed{seed:02d}.csv.gz"), index=False,
                          compression=dict(method="gzip", mtime=0))
pd.concat(prog).round(5).to_csv(os.path.join(ROOT, "data", "programme_terms.csv"), index=False)
print("programme rows", sum(map(len, prog)), "| student rows, seed 0:", len(s))
