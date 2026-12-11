"""All figures of the paper, as PDF (LaTeX) and PNG (Word)."""
from common import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300})
COL = dict(rmrb="#0B5FA5", reset="#D9822B", static="#8A8A8A", forget="#B58DB6", window="#7FA99B", cumulative="#B9A77C", labels="#7FB2DD", truth="#222222", finetune="#9C5B5B", formula="#555555")
NAME = dict(rmrb="RMRB (proposed)", reset="Detect and reset", static="Static", forget="Exponential forgetting", window="Sliding window",
            cumulative="Cumulative", labels="True regime labels", truth="True model", finetune="MLP fine-tuning")
RC = ["#E9E9E9", "#CFE3F5", "#F8DDB8", "#D9CDE8"]


def save(f, n):
    for e in ("pdf", "png"): f.savefig(os.path.join(ROOT, "figures", f"{n}.{e}"), bbox_inches="tight", pad_inches=0.03)
    plt.close(f)


def letter(ax, s, x=-0.02): ax.text(x, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")


def architecture():
    f, ax = plt.subplots(figsize=(7.4, 3.1)); ax.set(xlim=(0, 100), ylim=(0, 47)); ax.axis("off")
    def box(x, y, w, h, t, b, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=c, ec="#444444", lw=0.8))
        ax.text(x + w / 2, y + h - 2.0, t, ha="center", va="top", fontweight="bold", fontsize=8)
        ax.text(x + w / 2, y + h - 6.3, b, ha="center", va="top", fontsize=7.2, linespacing=1.35)
    def arr(a, b, t="", xy=None, **k):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#333333", shrinkA=0, shrinkB=0))
        if t: ax.text(*xy, t, fontsize=7.2, color="#333333", **{"ha": "center", "va": "center", **k})
    box(0, 13, 24, 21, "University", "programmes, students\nbudget, four stocks\nhidden regime $z_t$", "#F2F2F2")
    box(35, 28, 30, 19, "Continual-learning twin", "programme + student heads\nregime filter $\\pi_t(k)$\nexpert library $E_1,\\ldots,E_K$", "#DCEAF6")
    box(76, 13, 24, 21, "Agent deliberation", "five agents propose\nprices carry critiques\nmediator reconciles", "#FBE8CF")
    box(35, 0, 30, 16, "Governance layer", "funding floor, move limit\nformula fallback, audit log", "#E6F0E4")
    arr((24, 30), (35, 37), "term batch $D_t$", (25.5, 37.5))
    arr((65, 37), (76, 30), "response model", (75, 37.5))
    arr((76, 17), (65, 9), "agreed plan", (74.5, 9.5))
    arr((35, 9), (24, 17), "allocation $x_t$", (25.5, 9.5))
    arr((50, 28), (50, 16), "forecast error", (51, 22), ha="left")
    save(f, "fig1_architecture")


def trajectory():
    D = pd.read_csv(res("trajectory.csv")); g = {k: d.set_index("term") for k, d in D.groupby("twin")}
    z = g["rmrb"].regime.values; f, ax = plt.subplots(3, 1, figsize=(6.6, 4.3), sharex=True, height_ratios=[0.7, 2, 1.7], layout="constrained")
    for t in range(60):
        ax[0].add_patch(plt.Rectangle((t - .5, 1.1), 1, .8, fc=RC[z[t]], ec="none"))
        ax[0].add_patch(plt.Rectangle((t - .5, 0), 1, .8, fc=["#D0D0D0", "#8FBFE8", "#EFB66B", "#A98FCB", "#333333"][int(g["rmrb"].expert[t])], ec="none"))
    cuts = np.r_[0, np.flatnonzero(np.diff(z)) + 1, 60]; nm = ["stable", "digital", "cost", "AI"]
    for a, b in zip(cuts[:-1], cuts[1:]):
        ax[0].text((a + b - 1) / 2, 1.5, nm[z[a]], ha="center", va="center", fontsize=7.5); ax[0].text((a + b - 1) / 2, .4, f"E{int(g['rmrb'].expert[b-1]) + 1}", ha="center", va="center", fontsize=7.5)
        for q in ax[1:]: q.axvline(a - .5, color="#CCCCCC", lw=.7, zorder=0)
    ax[0].set(ylim=(-.05, 1.95), yticks=[.4, 1.5], yticklabels=["expert in use", "hidden regime"]); ax[0].tick_params(length=0); ax[0].spines[:].set_visible(False)
    for k, l in [("static", 1.2), ("reset", 1.3), ("truth", 1.2), ("rmrb", 2)]: ax[1].plot(g[k].welfare, color=COL[k], lw=l, label=NAME[k], ls="--" if k == "truth" else "-")
    ax[1].axhline(0, color="#777777", lw=.7); ax[1].set(ylabel="Welfare gain over\nformula (points)"); ax[1].legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, .98), columnspacing=1.2)
    for c, k in [("teaching", "#4C4C4C"), ("support", "#C4572E"), ("research", "#6A8F3C"), ("digital", "#0B5FA5")]:
        ax[2].plot(100 * g["rmrb"][c], color=k, lw=1.5); ax[2].text(60, 100 * g["rmrb"][c].iloc[-1], c, color=k, va="center", fontsize=7.5)
    ax[2].set(ylabel="Budget share\nunder RMRB (%)", xlabel="Term after deployment", xlim=(-.7, 59.7)); 
    for a, s in zip(ax, "abc"): letter(a, s, -.1)
    save(f, "fig4_trajectory")


def recovery():
    D = pd.read_csv(res("prediction_terms.csv.gz")); D = D[D.since < 6]; f, ax = plt.subplots(1, 3, figsize=(6.6, 2.35), layout="constrained")
    def pl(a, v, y, ks, s):
        for k in ks:
            m = D[(D.model == k) & (D.visit == v)].groupby(["seed", "since"])[y].mean().unstack(); mu, se = m.mean() * s, m.std() / np.sqrt(m.notna().sum()) * s
            a.plot(mu.index + 1, mu, "-o", ms=3, color=COL[k], lw=2 if k == "rmrb" else 1.2, label=NAME[k], zorder=3 if k == "rmrb" else 2); a.fill_between(mu.index + 1, mu - 1.96 * se, mu + 1.96 * se, color=COL[k], alpha=.15, lw=0)
    for a, v, t in [(ax[0], "first", "Programme head,\nfirst visit to a regime"), (ax[1], "return", "Programme head,\nreturn visit")]:
        pl(a, v, "rmse", ["static", "window", "reset", "rmrb"], 1000); a.axhline(15, color="#777777", lw=.8, ls=":"); a.set(title=t, ylim=(14, 39), xlabel="Term since switch", xticks=range(1, 7))
    ax[0].set_ylabel("RMSE (×10⁻³ stock units)");
    ax[1].text(6.2, 15.3, "observation noise", fontsize=7, color="#555555", ha="right")
    pl(ax[2], "return", "excess", ["static", "finetune", "window", "reset", "rmrb"], 1000); ax[2].set(title="Student head,\nreturn visit", xlabel="Term since switch", ylabel="Excess log loss (×10⁻³)", xticks=range(1, 7), yscale="log", ylim=(1, 130), yticks=[1, 10, 100], yticklabels=["1", "10", "100"]); ax[2].minorticks_off()
    h = {l: q for a in ax for q, l in zip(*a.get_legend_handles_labels())}; f.legend(h.values(), h.keys(), loc="outside lower center", ncol=5, columnspacing=1.2, handlelength=1.5)
    for a, s in zip(ax, "abc"): letter(a, s, -.08)
    save(f, "fig2_recovery")


def closed():
    C = pd.read_csv(res("closed_loop.csv")); f, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), width_ratios=[1, 1.25], layout="constrained")
    ks = ["cumulative", "window", "forget", "static", "reset", "rmrb", "labels", "truth"]; g = np.random.default_rng(1)
    for i, k in enumerate(ks):
        w = C[(C.tag == "twin") & (C.twin == k)].welfare.values; ax[0].scatter(w, i + g.uniform(-.18, .18, len(w)), s=7, color=COL[k], alpha=.5, lw=0); ax[0].plot([w.mean()] * 2, [i - .33, i + .33], color=COL[k], lw=2.5)
    ax[0].set(yticks=range(8), yticklabels=[NAME[k] for k in ks], xlabel="Mean welfare gain over formula (points)"); ax[0].axvline(0, color="#777777", lw=.7); ax[0].set_title("Twin, with Nash deliberation")
    cs = ["gain_academic", "gain_success", "gain_research", "gain_finance", "gain_equity"]; lab = ["Academic", "Student\nsuccess", "Research", "Finance", "Equity and\nwellbeing"]
    for j, (r, c, m, n) in enumerate([("nash", "#0B5FA5", "o", "Nash"), ("utilitarian", "#D9822B", "s", "Utilitarian"), ("average", "#8A8A8A", "^", "Averaged")]):
        d = C[(C.twin == "rmrb") & (C.rule == r) & C.tag.isin(["twin", "rule"])][cs]; mu = d.mean(); e = 1.96 * d.std() / np.sqrt(len(d))
        ax[1].errorbar(np.arange(5) + (j - 1) * .2, mu, e, fmt=m, ms=4.5, color=c, lw=1.2, label=n)
    ax[1].axhline(0, color="#777777", lw=.7); ax[1].set(xticks=range(5), ylabel="Gain over formula (points)", ylim=(-2, 4.3)); ax[1].set_xticklabels(lab, fontsize=7); ax[1].set_title("Who gains under each rule"); ax[1].legend(loc="upper center", ncol=3, columnspacing=.6, handletextpad=.1, fontsize=7.2)
    letter(ax[0], "a", -.04); letter(ax[1], "b", -.08); save(f, "fig3_closed_loop")


def robust():
    T = pd.read_csv(res("table_robustness.csv")); f, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), width_ratios=[1.5, 1], layout="constrained")
    W = list(dict.fromkeys(T.world))[::-1]
    for k, c, o, n, m in [("reset", "#0B5FA5", .13, "vs. detect and reset", "o"), ("static", "#8A8A8A", -.13, "vs. static twin", "s")]:
        q = T[T.versus == k].set_index("world").loc[W]; ax[0].errorbar(q["diff"], np.arange(len(W)) + o, xerr=[q["diff"] - q.lo, q.hi - q["diff"]], fmt=m, ms=4, color=c, lw=1.2, label=n)
    ax[0].axvline(0, color="#333333", lw=.8); ax[0].set(yticks=range(len(W)), yticklabels=W, xlabel="RMRB advantage (points, 95% CI)"); ax[0].legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2)
    R = pd.read_csv(res("admm_trace.csv"))
    for P, c, l in [(8, "#0B5FA5", "32 decisions"), (256, "#D9822B", "1,024 decisions")]:
        q = R[R.P == P].assign(m=lambda d: d[["primal", "dual"]].max(axis=1)); ax[1].semilogy(q.groupby("it").m.median(), color=c, lw=1.6, label=l)
    ax[1].axhline(1e-3, color="#777777", lw=.8, ls=":"); ax[1].set(xlabel="Negotiation round", ylabel="Larger residual (mean cell budget)", yticks=[.1, .01, .001], yticklabels=["0.1", "0.01", "0.001"]); ax[1].minorticks_off(); ax[1].legend(loc="upper right")
    letter(ax[0], "a", -.04); letter(ax[1], "b", -.1); save(f, "fig5_robustness_scaling")


if __name__ == "__main__":
    for fn in (architecture, trajectory, recovery, closed, robust):
        try: fn()
        except FileNotFoundError as e: print("skipped", fn.__name__, e)
