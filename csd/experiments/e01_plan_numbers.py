"""E01: recompute the numbers quoted in the research plan (sections 1.1 and 5.2)."""
import json, sys
from fractions import Fraction as F
from math import factorial
import mpmath
sys.path.insert(0, "src")
from csd.normalize import CONSTANTS
from csd.evaluate import make_candidate, partial_sums

mpmath.mp.dps = 50
out = {}
# 1.1: pi = 2 sum n!/(2n+1)!!, 20 terms n=0..19 ; Leibniz 20 terms
def dfact(m):
    r = 1
    while m > 1:
        r *= m; m -= 2
    return r
S_euler = 2 * sum(F(factorial(n), dfact(2 * n + 1)) for n in range(20))
S_leib = 4 * sum(F((-1) ** n, 2 * n + 1) for n in range(20))
out["euler_pi_20_abs_err"] = mpmath.nstr(abs(mpmath.pi - mpmath.mpf(S_euler.numerator) / S_euler.denominator), 6)
out["leibniz_pi_20_abs_err"] = mpmath.nstr(abs(mpmath.pi - mpmath.mpf(S_leib.numerator) / S_leib.denominator), 6)
# term ratio check
t = lambda n: F(factorial(n), dfact(2 * n + 1))
out["euler_ratio_ok"] = all(t(n + 1) / t(n) == F(n + 1, 2 * n + 3) for n in range(30))
# 5.2: J_20/m bounds and true errors
rows = []
for name in ["pi", "log2", "catalan", "zeta3"]:
    c = CONSTANTS[name]
    for lab, P in [("r1", [F(2, 3)]), ("r2", [F(16, 17), F(-8, 17)])]:
        cand = make_candidate(c.kappa, c.alpha, c.k, c.A, c.B, P)
        S, J = partial_sums(cand, 20)
        ub = J / cand.B_lower
        true_err = c.reference() - mpmath.mpf(S.numerator) / S.denominator
        rows.append({"const": name, "residual": lab, "q_upper": str(cand.q_upper),
                     "J20_over_m": mpmath.nstr(mpmath.mpf(ub.numerator) / ub.denominator, 4),
                     "true_err": mpmath.nstr(true_err, 4)})
out["sec5_2"] = rows
print(json.dumps(out, indent=1))
json.dump(out, open("results/e01_plan_numbers.json", "w"), indent=1)
