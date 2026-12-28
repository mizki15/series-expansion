"""Redraw the three report figures from the experiment CSVs (plain matplotlib).

Usage:  python experiments/make_figures.py      (run from the csd/ folder or anywhere)
Reads results/e03_h1_residuals.csv, e04_cost_stopping.csv, e07_stability.csv;
writes results/plots/fig1_h1_residual_rates.png, fig2_h2_cost.png, fig3_h3_stability.png
"""
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "results" / "plots"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 10, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "savefig.dpi": 400, "savefig.bbox": "tight"})

e3 = pd.read_csv(RES / "e03_h1_residuals.csv")
e4 = pd.read_csv(RES / "e04_cost_stopping.csv")
e7 = pd.read_csv(RES / "e07_stability.csv")

# ---------------- Figure 1: H1
rows = []
for name, g in e3[e3.degB >= 2].groupby("name"):
    g = g.sort_values("D")
    sd = np.polyfit(g.D, -np.log10(g.q_direct_upper), 1)[0]
    gc = g.dropna(subset=["q_cheb"]); gc = gc[gc.D % gc.degB == 0]
    sc = np.polyfit(gc.D, -np.log10(gc.q_cheb), 1)[0] if len(gc) >= 2 else np.nan
    rows.append(dict(name=name, family=g.family.iloc[0], walsh=np.log10(g.rho_star.iloc[0]), direct=sd, cheb=sc))
h1 = pd.DataFrame(rows)
sub = h1[h1.family.isin(["D3", "D4_pos", "D4_mixed"])]
g = e3[e3.name == "1+x+x^2"].sort_values("D"); gc = g[g.D % 2 == 0]
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
a.plot(g.D, np.log10(g.walsh_lower), "-", color="#6B6B6B", lw=1.2, label="lower bound for any residual")
a.plot(gc.D, np.log10(gc.q_cheb), "s--", color="#4C72B0", ms=5, lw=1, mfc="white", label="Chebyshev in B")
a.plot(g.D, np.log10(g.q_direct_upper), "o-", color="#C44E52", ms=5, lw=1.6, label="direct optimum")
a.set_xlabel("residual degree D"); a.set_ylabel("log$_{10}$ max$|1-BP|$")
a.set_title("$B=1+x+x^2$: direct residual tracks the bound"); a.legend(loc="lower left"); a.margins(0.04)
lim = [sub.walsh.min() - 0.05, sub.walsh.max() + 0.05]
b.plot(lim, lim, "-", color="#B0B0B0", lw=1, zorder=0, label="slope = bound rate")
b.scatter(sub.walsh, sub.cheb, s=18, marker="s", facecolor="white", edgecolor="#4C72B0", lw=1, label="Chebyshev in B")
b.scatter(sub.walsh, sub.direct, s=16, marker="o", color="#C44E52", label="direct optimum")
b.set_xlabel("bound rate log$_{10}\\rho_*$ (digits / degree)"); b.set_ylabel("observed digits / degree")
b.set_title("103 denominators: direct reaches the rate"); b.legend(loc="upper left")
b.set_xlim(lim); b.set_ylim(-0.05, max(sub.direct.max(), lim[1]) + 0.08)
for ax, l in ((a, "a"), (b, "b")):
    ax.text(-0.18, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=12)
fig.savefig(OUT / "fig1_h1_residual_rates.png"); plt.close(fig)

# ---------------- Figure 2: H2
ok = e4[e4.status == "ok"]
lin1000 = ok[(ok.const != "pi_3sqrt3") & (ok.p == 1000)].pivot_table(index="D", columns="const", values="t_median")
q = e4[(e4.const == "pi_3sqrt3") & (e4.p == 1000)].copy(); q["cap"] = q.height_cap.astype(str)
cols = {"log2": "#4C72B0", "pi": "#DD8452", "zeta2": "#55A868", "catalan": "#8172B3", "zeta3": "#937860", "zeta5": "#C44E52"}
labs = {"log2": "log 2", "pi": "π", "zeta2": "ζ(2)", "catalan": "G", "zeta3": "ζ(3)", "zeta5": "ζ(5)"}
mk = {"log2": "o", "pi": "s", "zeta2": "^", "catalan": "D", "zeta3": "v", "zeta5": "P"}
order = ["zeta5", "zeta3", "catalan", "zeta2", "pi", "log2"]; nudge = {"zeta3": 1.18, "catalan": 0.84}
capcols = {"100": "#C44E52", "10000": "#DD8452", "100000000": "#55A868", "10000000000000000": "#4C72B0", "exact": "#6B6B6B"}
caplab = {"100": "denominators ≤ 10²", "10000": "≤ 10⁴", "100000000": "≤ 10⁸", "10000000000000000": "≤ 10¹⁶", "exact": "exact optimum"}
capmk = {"100": "o", "10000": "s", "100000000": "^", "10000000000000000": "D", "exact": "v"}
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4.8), layout="constrained")
for c in order:
    a.plot(lin1000.index, lin1000[c], marker=mk[c], color=cols[c], ms=4.5, lw=1.2)
    a.text(8.25, lin1000[c].iloc[-1] * nudge.get(c, 1.0), labs[c], color=cols[c], va="center", fontsize=10)
a.set_yscale("log"); a.set_xlabel("residual degree D"); a.set_ylabel("time to 1000 certified digits (s)")
a.set_title("$B=1+x$: low degree is fastest"); a.set_xlim(0.7, 9.0)
handles = []
for cap in caplab:
    s = q[q.design.str.startswith("direct") & (q.cap == cap)].sort_values("D")
    h, = b.plot(s[s.status == "ok"].D, s[s.status == "ok"].t_median, marker=capmk[cap], color=capcols[cap], ms=4.5, lw=1.2, label=caplab[cap])
    handles.append(h)
    stp = s[s.status != "ok"]
    if len(stp):
        b.scatter(stp.D, [80] * len(stp), marker=capmk[cap], facecolor="white", edgecolor=capcols[cap], s=28, zorder=3)
ch = q[q.design.str.startswith("chebB")].sort_values("D")
h, = b.plot(ch.D, ch.t_median, "x--", color="black", ms=6, lw=1, label="Chebyshev in B"); handles.append(h)
handles.append(Line2D([], [], marker="v", ls="", mfc="white", mec="#6B6B6B", label="stopped at 60 s"))
b.set_yscale("log"); b.set_ylim(0.2, 150); b.set_xlabel("residual degree D"); b.set_ylabel("time to 1000 certified digits (s)")
b.set_title("$B=1+x+x^2$: small coefficients win"); b.margins(x=0.05)
b.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=3, fontsize=9)
for ax, l in ((a, "a"), (b, "b")):
    ax.text(-0.18, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=12)
fig.savefig(OUT / "fig2_h2_cost.png"); plt.close(fig)

# ---------------- Figure 3: H3 and stability
h3 = ok[ok.N_prior.notna() & ok.N_post.notna()].copy()
h3["saved"] = h3.N_prior.astype(float) - h3.N_post.astype(float)
d1 = h3[(h3.D == 1) & (h3.const != "pi_3sqrt3")]
pi1 = d1[d1.const == "pi"].sort_values("p")
pred = [math.log(8 / (math.sqrt(math.pi / (2 * N)) + 1 / (2 * N)), 3) for N in pi1.N_prior.astype(float)]
st = e7[e7.const == "pi"]
dcol = {1: "#4C72B0", 2: "#55A868", 4: "#DD8452", 8: "#C44E52"}; dmk = {1: "o", 2: "s", 4: "^", 8: "D"}
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
for c in order:
    s = d1[d1.const == c].sort_values("p")
    a.plot(s.p, s.saved, marker=mk[c], color=cols[c], ms=5, lw=1, label=labs[c])
a.plot(pi1.p, pred, ":", color=cols["pi"], lw=2, label="π, predicted")
a.set_xscale("log"); a.set_xticks([30, 100, 300, 1000]); a.set_xticklabels(["30", "100", "300", "1000"])
a.set_xlabel("certified digits p"); a.set_ylabel("terms saved by posterior bound")
a.set_title("Posterior stopping saves only a few terms"); a.legend(loc="upper left", ncols=2, fontsize=9); a.set_ylim(0, 11)
for D in [1, 2, 4, 8]:
    s = st[st.D == D]
    b.plot(s.n, s.log10_arb200_rel_radius, marker=dmk[D], markevery=6, ms=4, color=dcol[D], lw=1.2, label=f"D = {D}")
b.axhline(0, color="#6B6B6B", lw=0.8, ls="--", label="no correct digit above")
b.set_xlabel("term index n"); b.set_ylabel("log$_{10}$ relative error radius")
b.set_title("Recurrence loses digits fast for D ≥ 4"); b.legend(loc="upper left", fontsize=9); b.margins(0.04)
for ax, l in ((a, "a"), (b, "b")):
    ax.text(-0.18, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=12)
fig.savefig(OUT / "fig3_h3_stability.png"); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("fig*.png")))
