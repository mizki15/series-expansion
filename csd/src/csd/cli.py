"""Command line: evaluate | verify | discover.  Exit codes: 0 ok, 1 internal, 2 bad input, 3 not certified, 4 resource limit."""
import argparse, json, sys
from fractions import Fraction as F


def _digits(x, p):
    s = (x * 10**p).numerator // (x * 10**p).denominator
    t = str(abs(s)).rjust(p + 1, "0")
    return ("-" if s < 0 else "") + t[:-p] + "." + t[-p:]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="csd")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate", help="certified enclosure of a built-in constant")
    e.add_argument("--constant", required=True)
    e.add_argument("--degree", type=int, default=3, help="residual degree D")
    e.add_argument("--digits", type=int, required=True, help="absolute error 10^-digits")
    e.add_argument("--out")
    v = sub.add_parser("verify", help="independently re-check a certificate")
    v.add_argument("--certificate", required=True)
    d = sub.add_parser("discover", help="certified optimal residual for a denominator B")
    d.add_argument("--B", required=True, help="coefficients, ascending, e.g. '1,1,1'")
    d.add_argument("--degree", type=int, required=True)
    d.add_argument("--max-denominator", type=int, default=0)
    a = ap.parse_args(argv)
    try:
        from .normalize import CONSTANTS
        if a.cmd == "evaluate":
            if a.constant not in CONSTANTS:
                print(f"unknown constant; choose from {sorted(CONSTANTS)}", file=sys.stderr); return 2
            spec = CONSTANTS[a.constant]
            from .search import chebyshev_residual, lp_minimax
            from .certify import certify_positive
            from .polynomial import ptrim
            if len(spec.B) == 2:
                m, M = certify_positive(spec.B)
                P, _ = chebyshev_residual(spec.B, a.degree, m, M)
            else:
                P = lp_minimax(spec.B, list(range(a.degree - len(spec.B) + 2)), basis="chebyshev")["P"]
                P = ptrim([c.limit_denominator(10**4) for c in P])
            from .export import make_certificate
            cert = make_certificate(spec, P, F(1, 10**a.digits))
            mid = F(cert["enclosure"]["value"])
            print(_digits(mid, a.digits))
            print(f"N={cert['enclosure']['N']} method={cert['enclosure']['method']} q<={float(F(cert['q_upper'])):.3g}", file=sys.stderr)
            if a.out:
                json.dump(cert, open(a.out, "w"), indent=1)
            return 0
        if a.cmd == "verify":
            from .verify import verify_certificate
            ok, msgs = verify_certificate(json.load(open(a.certificate)))
            print("VERIFIED" if ok else "REJECTED: " + "; ".join(msgs))
            return 0 if ok else 3
        if a.cmd == "discover":
            from .search import lp_minimax, walsh_lower_bound
            from .certify import uniform_norm
            from .polynomial import ptrim, psub, pmul
            B = ptrim([F(c) for c in a.B.split(",")])
            b = len(B) - 1
            res = lp_minimax(B, list(range(a.degree - b + 1)), basis="chebyshev")
            P = res["P"]
            if a.max_denominator:
                P = ptrim([c.limit_denominator(a.max_denominator) for c in P])
            lo, hi = uniform_norm(psub([1], pmul(B, P)))
            print(json.dumps({"P": [str(c) for c in P], "q_upper": str(hi), "q_upper_float": float(hi),
                              "optimum_lower": float(res["lower"]), "walsh_lower": float(walsh_lower_bound(B, a.degree))}, indent=1))
            return 0
    except (ValueError, KeyError) as ex:
        print(f"input error: {ex}", file=sys.stderr); return 2
    except RuntimeError as ex:
        print(f"not certified: {ex}", file=sys.stderr); return 3
    return 1


if __name__ == "__main__":
    sys.exit(main())
