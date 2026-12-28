"""E05: certified 1e-100 enclosures with independent verification (minimum success criterion 10.1)."""
import csv, json, sys, time
from fractions import Fraction as F
import mpmath
sys.path.insert(0, "src")
from csd.normalize import CONSTANTS, log_spec, arctan_spec
from csd.export import make_certificate
from csd.verify import verify_certificate
from csd.search import chebyshev_residual, lp_minimax
from csd.certify import certify_positive
from csd.polynomial import ptrim

mpmath.mp.dps = 150
EPS = F(1, 10**100)
specs = [CONSTANTS[n] for n in ["pi", "log2", "catalan", "zeta2", "zeta3", "zeta5"]]
specs += [log_spec(a) for a in [2, 3, 5, 7, 10]] + [arctan_spec(t) for t in [F(1, 2), F(1, 3), F(1, 5), F(2), F(5)]]
rows = []
for s in specs + [CONSTANTS["pi_3sqrt3"]]:
    if len(s.B) == 2:
        m, M = s.B[0], s.B[0] + s.B[1]
        P, _ = chebyshev_residual(s.B, 3, m, M); design = "chebyshev D=3 (optimal for linear B)"
    else:
        lp = lp_minimax(s.B, [0, 1, 2], basis="chebyshev")
        P = ptrim([c.limit_denominator(10**4) for c in lp["P"]]); design = "direct D=4, denominators <= 1e4"
    t = time.perf_counter()
    cert = make_certificate(s, P, EPS)
    t_eval = cert["eval_seconds"]
    t = time.perf_counter()
    ok, msgs = verify_certificate(cert)
    t_ver = time.perf_counter() - t
    lo, hi = F(cert["enclosure"]["lo"]), F(cert["enclosure"]["hi"])
    ref = s.reference()
    inside = mpmath.mpf(lo.numerator) / lo.denominator <= ref <= mpmath.mpf(hi.numerator) / hi.denominator
    fn = "results/certificates/" + s.name.replace("/", "_").replace("(", "_").replace(")", "") + ".json"
    json.dump(cert, open(fn, "w"), indent=1)
    rows.append({"constant": s.name, "design": design, "q_upper": float(F(cert["q_upper"])),
                 "N": cert["enclosure"]["N"], "method": cert["enclosure"]["method"],
                 "width": mpmath.nstr(mpmath.mpf((hi - lo).numerator) / (hi - lo).denominator, 3), "verified": ok, "ref_inside": inside,
                 "eval_s": round(t_eval, 4), "verify_s": round(t_ver, 2), "certificate": fn})
    print(rows[-1], msgs, flush=True)
# pi from pi/(3 sqrt 3): multiply enclosure by rational bounds of 3 sqrt 3 = sqrt 27 (outward)
from math import isqrt
c = json.load(open("results/certificates/pi_3sqrt3.json"))
lo, hi = F(c["enclosure"]["lo"]), F(c["enclosure"]["hi"])
S = 10**110
s_lo, s_hi = F(isqrt(27 * S * S), S), F(isqrt(27 * S * S) + 1, S)
plo, phi = lo * s_lo, hi * s_hi
rows.append({"constant": "pi (via 1+x+x^2)", "design": "3*sqrt(3) * certified C0", "q_upper": rows[-1]["q_upper"],
             "N": rows[-1]["N"], "method": rows[-1]["method"], "width": mpmath.nstr(mpmath.mpf((phi - plo).numerator) / (phi - plo).denominator, 3),
             "verified": rows[-1]["verified"],
             "ref_inside": mpmath.mpf(plo.numerator) / plo.denominator <= mpmath.pi <= mpmath.mpf(phi.numerator) / phi.denominator,
             "eval_s": "", "verify_s": "", "certificate": "results/certificates/pi_3sqrt3.json"})
print(rows[-1])
with open("results/e05_certified_100.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
