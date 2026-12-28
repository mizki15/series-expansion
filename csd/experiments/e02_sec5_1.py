"""E02: B = 1+x+x^2. Lattice optimum (plan 5.1) vs certified continuous optimum vs bounds."""
import json, sys, time
from fractions import Fraction as F
sys.path.insert(0, "src")
from csd.search import lattice_search_linear, lp_minimax, chebyshev_residual, walsh_lower_bound, walsh_rho
from csd.certify import uniform_norm

B = [1, 1, 1]
t = time.perf_counter()
lat = lattice_search_linear(B, 36, range(0, 73), range(-72, 73))
tl = time.perf_counter() - t
out = {"lattice": {"n": lat["n_candidates"], "n_certified": lat["n_certified"],
                   "opt_lower": str(lat["best_value_lower"]), "opt_upper_minus_1_12": float(lat["best_value_upper"] - F(1, 12)),
                   "argmin": [[str(c) for c in P] for P in lat["argmin"]], "seconds": tl}}
rows = []
for D in range(2, 11):
    lp = lp_minimax(B, list(range(D - 1)), basis="chebyshev")
    ell = D // 2
    Pc, rc = chebyshev_residual(B, ell, F(1), F(3)) if ell >= 1 else (None, None)
    qc = uniform_norm(rc, F(1, 10**30))[1] if rc else F(1)
    if ell == 0:
        qc = F(1, 2)  # constant P optimum (ell=1 has degree 2 anyway)
    rows.append({"D": D, "direct_lower": float(lp["lower"]), "direct_upper": float(lp["upper"]),
                 "dual_ok": lp["dual_ok"], "cheb_in_B": float(qc), "walsh_lower": float(walsh_lower_bound(B, D))})
    print(rows[-1], flush=True)
out["by_degree"] = rows
out["rho_star"] = float(walsh_rho(B))
lp3 = lp_minimax(B, [0, 1])
out["deg3_continuous"] = {"P": [str(c) for c in lp3["P"]], "lower": str(lp3["lower"]), "upper": float(lp3["upper"])}
print(json.dumps({k: v for k, v in out.items() if k != "by_degree"}, indent=1))
json.dump(out, open("results/e02_sec5_1.json", "w"), indent=1)
