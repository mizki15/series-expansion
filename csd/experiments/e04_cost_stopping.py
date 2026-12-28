"""E04 (H2, H3): cost of certified evaluation vs residual design, and prior vs posterior stopping.

For each target constant, residual design and precision p (absolute error 10^-p):
  N_prior, N_post (first n with certified width <= 2*10^-p under each rule), adaptive N,
  wall time (mpq exact backend; median of R repeats), deterministic op counts, final bit length.
Designs:
  B = 1+x (pi, log2, catalan, zeta2, zeta3, zeta5): Chebyshev residual of degree D = 1..8
      (proved optimal for linear B, so 'direct' == 'Chebyshev-in-B' here).
  B = 1+x+x^2 (pi/(3 sqrt 3)): Chebyshev-in-B (D = 2,4,6,8) and certified direct optimum
      (D = 2..8) rationalized with denominator caps 10^2, 10^4, 10^8, 10^16, exact Remez (10^45).
"""
import csv, json, statistics, sys, time
from fractions import Fraction as F
sys.path.insert(0, "src")
from csd.normalize import CONSTANTS
from csd.evaluate import make_candidate, evaluate
from csd.search import chebyshev_residual, lp_minimax
from csd.polynomial import ptrim

P_LIST = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [30, 100, 300, 1000]
BUDGET_HEAVY = 80
REPEATS = int(sys.argv[2]) if len(sys.argv) > 2 else 5


def designs():
    out = []
    for name in ["pi", "log2", "catalan", "zeta2", "zeta3", "zeta5"]:
        c = CONSTANTS[name]
        for D in range(1, 9):
            P, _ = chebyshev_residual(c.B, D, F(1), F(2))
            out.append((name, f"cheb_D{D}", D, "inf", P))
    c = CONSTANTS["pi_3sqrt3"]
    for ell in range(1, 5):
        P, _ = chebyshev_residual(c.B, ell, F(1), F(3))
        out.append(("pi_3sqrt3", f"chebB_D{2*ell}", 2 * ell, "inf", P))
    for D in range(2, 9):
        lp = lp_minimax(c.B, list(range(D - 1)), basis="chebyshev")
        Pex = lp["P"]
        for cap in [10**2, 10**4, 10**8, 10**16, None]:
            P = Pex if cap is None else ptrim([x.limit_denominator(cap) for x in Pex])
            out.append(("pi_3sqrt3", f"direct_D{D}_cap{'exact' if cap is None else cap}", D,
                        "exact" if cap is None else str(cap), P))
    return out


def main():
    import os
    budget = float(os.environ.get("BUDGET", "150")); t0 = time.time()
    path = "results/e04_cost_stopping.csv"
    rows = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    done = {(r["const"], r["design"], int(r["p"])) for r in rows}
    ds = designs()
    print(len(ds), "designs", flush=True)
    for name, label, D, cap, P in ds:
        c = CONSTANTS[name]
        cand = make_candidate(c.kappa, c.alpha, c.k, c.A, c.B, P)
        height = max(max(abs(x.numerator).bit_length(), x.denominator.bit_length()) for x in P)
        for p in P_LIST:
            if (name, label, p) in done:
                continue
            if time.time() - t0 > budget:
                print("budget reached", flush=True); return
            heavy = height > 40 and p >= 1000
            if heavy and time.time() - t0 > BUDGET_HEAVY:
                print("heavy row deferred to next chunk", flush=True); return
            eps = F(1, 10**p)
            res = {}
            for mode in (["adaptive"] if heavy else ["prior", "posterior", "adaptive"]):
                reps = 1 if heavy else (REPEATS if mode == "adaptive" else 1)
                ts = []
                for _ in range(reps):
                    r = evaluate(cand, eps, mode=mode, backend="mpq", time_limit=60 if heavy else 600)
                    ts.append(r.get("eval_s", float("nan")))
                res[mode] = (r, ts)
            for mode in ["prior", "posterior"]:
                res.setdefault(mode, ({"N": ""}, [float("nan")]))
            ra, ts = res["adaptive"]
            ok = ra["status"] == "ok"
            ref = c.reference
            rows.append({"const": name, "design": label, "D": D, "height_cap": cap, "coef_bits": height,
                         "q_upper": float(cand.q_upper), "state_dim": cand.state_dim, "p": p,
                         "N_prior": res["prior"][0].get("N"), "N_post": res["posterior"][0].get("N"),
                         "N_adaptive": ra.get("N"), "method": ra.get("method"),
                         "t_median": statistics.median(ts) if ra["status"] == "ok" else "", "t_q1": statistics.quantiles(ts, n=4)[0] if len(ts) > 1 else ts[0],
                         "t_q3": statistics.quantiles(ts, n=4)[2] if len(ts) > 1 else ts[0],
                         "ops_mul": ra["ops"]["mul"] if ok else "", "ops_add": ra["ops"]["add"] if ok else "",
                         "ops_div": ra["ops"]["div"] if ok else "", "final_bits": ra.get("bits"), "repeats": len(ts),
                         "t_prior": res["prior"][1][0], "t_post": res["posterior"][1][0], "status": ra["status"]})
            print(rows[-1]["const"], label, p, rows[-1]["N_prior"], rows[-1]["N_post"], rows[-1]["t_median"], rows[-1]["status"], flush=True)
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
