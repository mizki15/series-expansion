"""E07: numerical stability of the forward moment recurrence (Theorem 4) in floating point.

Relative error of t_n computed with float64 and with Arb balls (fixed working precision)
against the exact rational t_n, for B = 1+x (pi weight, log2 weight, zeta5 weight) and
residual degrees D = 1, 2, 4, 8.  Arb balls report their own certified radius."""
import csv, sys
from fractions import Fraction as F
import flint, mpmath
def lg(x):
    x = abs(F(x))
    return float(mpmath.log10(x.numerator) - mpmath.log10(x.denominator)) if x else float("-inf")
sys.path.insert(0, "src")
from csd.normalize import CONSTANTS
from csd.evaluate import make_candidate
from csd.recurrence import MomentRecurrence
from csd.search import chebyshev_residual

NMAX = 60
rows = []
for name in ["pi", "log2", "zeta5"]:
    c = CONSTANTS[name]
    for D in [1, 2, 4, 8]:
        P, r = chebyshev_residual(c.B, D, F(1), F(2))
        cand = make_candidate(c.kappa, c.alpha, c.k, c.A, c.B, P)
        mi = max(len(cand.AP), len(cand.A)) - 1
        ex = MomentRecurrence(r, c.alpha, c.k, mi)
        fl = MomentRecurrence(r, c.alpha, c.k, mi, conv=float)
        flint.ctx.prec = 200
        ab = MomentRecurrence(r, c.alpha, c.k, mi, conv=lambda x: flint.arb(flint.fmpq(x.numerator, x.denominator)))
        for n in range(NMAX + 1):
            Me, Mf, Ma = ex.moments(), fl.moments(), ab.moments()
            te = c.kappa * sum(co * Me[c.k][j] for j, co in enumerate(cand.AP))
            tf = float(c.kappa) * sum(float(co) * Mf[c.k][j] for j, co in enumerate(cand.AP))
            ta = flint.arb(flint.fmpq(c.kappa.numerator, c.kappa.denominator)) * sum(
                flint.arb(flint.fmpq(co.numerator, co.denominator)) * Ma[c.k][j] for j, co in enumerate(cand.AP))
            if te == 0:
                print("exact zero term", name, D, n); relf = rad = float("nan")
            else:
                relf = lg((F(tf) - te) / te)   # log10 relative error (exact); float underflow -> 0
                rad = lg(F(ta.rad().str(30, radius=False)) / te)
            rows.append({"const": name, "D": D, "n": n, "log10_abs_t_exact": float(F(abs(te)).numerator.bit_length() - F(abs(te)).denominator.bit_length()) * 0.30103, "log10_rel_err_float64": relf,
                         "log10_arb200_rel_radius": rad, "arb_contains_exact": ta.contains(flint.fmpq(te.numerator, te.denominator))})
            ex.advance(Me); fl.advance(Mf); ab.advance(Ma)
with open("results/e07_stability.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
import collections
for (name, D), grp in collections.OrderedDict(((r["const"], r["D"]), None) for r in rows).items():
    g = [r for r in rows if r["const"] == name and r["D"] == D]
    first_bad = next((r["n"] for r in g if not (r["log10_rel_err_float64"] < -6)), None)
    print(name, D, "float64 log10 rel err at n=5,20,60:", ["%.1f" % g[i]["log10_rel_err_float64"] for i in (5, 20, 60)],
          "first n rel>1e-6:", first_bad, "| arb200 log10 rel radius n=5,20,60:", ["%.1f" % g[i]["log10_arb200_rel_radius"] for i in (5, 20, 60)],
          "all contain:", all(r["arb_contains_exact"] for r in g))
