"""E03 (H1): certified optimal residual norm vs Chebyshev-in-B vs Bernstein-Walsh bound.

For each denominator B and each residual degree D:
  q_direct  = certified [lower, upper] of min_{deg P <= D - deg B} ||1 - B P||   (LP + Remez + exact dual)
  q_cheb    = best Chebyshev-in-B residual of degree <= D (uses only the range [m, M] of B)
  walsh     = rho_*^{-D}, a proven lower bound for every residual of degree <= D
Families: D1/D2 linear B (theorem: Chebyshev is exactly optimal), D3 hand-picked, D4 random (seed fixed).
"""
import csv, json, random, sys, time
from fractions import Fraction as F
from multiprocessing import Pool
sys.path.insert(0, "src")
from csd.search import lp_minimax, chebyshev_residual, walsh_rho
from csd.certify import certify_positive, uniform_norm
from csd.polynomial import ptrim, pdeg

SEED = 20261228
TOL = F(1, 10**30)


def families():
    fam = []
    for a in [2, 3, 5, 7, 10]:
        fam.append(("D2_log", f"log{a}", [1, a - 1]))
    for t in [F(1, 2), F(1, 3), F(1, 5), F(2), F(5)]:
        fam.append(("D2_arctan", f"arctan{t}", [1, t * t]))
    fam.append(("D1", "1+x", [1, 1]))
    fam += [("D3", "1+x+x^2", [1, 1, 1]), ("D3", "1+x^2+x^4", [1, 0, 1, 0, 1]), ("D3", "1+x+x^3", [1, 1, 0, 1])]
    rng = random.Random(SEED)
    for deg in range(2, 7):
        for i in range(10):   # non-negative coefficients
            b = [F(rng.randint(1, 9))] + [F(rng.randint(0, 9)) for _ in range(deg - 1)] + [F(rng.randint(1, 9))]
            fam.append(("D4_pos", f"pos_d{deg}_{i}", b))
        for i in range(10):   # mixed signs, positivity certified
            while True:
                b = [F(0)] + [F(rng.randint(-9, 9)) for _ in range(deg - 1)] + [F(rng.choice([-1, 1]) * rng.randint(1, 9))]
                lo = uniform_norm(b, F(1, 10**6))  # crude size
                mn = min(sum(c * F(j, 64) ** e for e, c in enumerate(b)) for j in range(65))
                b[0] = -mn + F(rng.randint(1, 20), 4)
                if certify_positive(b, TOL) is not None:
                    break
            fam.append(("D4_mixed", f"mix_d{deg}_{i}", b))
    return fam


def run(item):
    family, name, B = item
    B = ptrim([F(c) for c in B])
    b = pdeg(B)
    m, M = certify_positive(B, TOL)
    rho = float(walsh_rho(B))
    rows = []
    Dmax = b + 10 if family.startswith("D4") else b + 14
    import math
    Dmax = min(Dmax, max(b + 2, int(12 / math.log10(rho))))  # keep rho^-D >= 1e-12 (LP start + 60-digit Remez)
    for D in range(max(b, 1), Dmax + 1):
        t = time.perf_counter()
        lp = lp_minimax(B, list(range(D - b + 1)), basis="chebyshev")
        ell = D // b
        if ell >= 1:
            _, rc = chebyshev_residual(B, ell, m, M)
            qc = uniform_norm(rc, TOL)[1]
        else:
            qc = None
        rows.append({"family": family, "name": name, "B": " ".join(str(c) for c in B), "degB": b, "D": D,
                     "M_over_m": float(M / m), "rho_star": rho,
                     "q_direct_lower": float(lp["lower"]), "q_direct_upper": float(lp["upper"]),
                     "dual_ok": lp["dual_ok"], "q_cheb": float(qc) if qc is not None else "",
                     "walsh_lower": rho ** (-D), "seconds": round(time.perf_counter() - t, 2)})
    return rows


if __name__ == "__main__":
    import os
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 150
    t0 = time.time()
    fam = families()
    json.dump([(f, n, [str(c) for c in B]) for f, n, B in fam], open("results/e03_families.json", "w"), indent=0)
    path = "results/e03_h1_residuals.csv"
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {r["name"] for r in csv.DictReader(f)}
    todo = [x for x in fam if x[1] not in done]
    print("todo", len(todo), "of", len(fam), flush=True)
    new = not os.path.exists(path)
    out = open(path, "a", newline="")
    w = None
    pool = Pool(4)
    try:
        for rows in pool.imap_unordered(run, todo):
            if w is None:
                w = csv.DictWriter(out, fieldnames=list(rows[0].keys()))
                if new: w.writeheader()
            w.writerows(rows); out.flush()
            if time.time() - t0 > budget:
                break
    finally:
        pool.terminate()
        out.close()
    print("done this chunk", flush=True)
