"""Certificate records (JSON-serializable, exact rationals as strings)."""
import hashlib, json, platform, sys
from fractions import Fraction
from .evaluate import make_candidate, evaluate, partial_sums
from . import __version__


def _s(x):
    return str(Fraction(x))


def make_certificate(spec, P, eps, mode="adaptive", backend="fraction"):
    cand = make_candidate(spec.kappa, spec.alpha, spec.k, spec.A, spec.B, P)
    res = evaluate(cand, eps, mode=mode, backend=backend)
    if res["status"] != "ok":
        raise RuntimeError(res)
    N = res["N"]
    S, J = partial_sums(cand, N)
    cert = {
        "csd_version": __version__,
        "integral": {"name": spec.name, "kappa": _s(spec.kappa), "alpha": _s(spec.alpha), "log_power": spec.k,
                     "A": [_s(a) for a in spec.A], "B": [_s(b) for b in spec.B], "note": spec.note},
        "P": [_s(c) for c in cand.P], "residual": [_s(c) for c in cand.r],
        "B_lower": _s(cand.B_lower), "B_upper": _s(cand.B_upper), "q_upper": _s(cand.q_upper),
        "state_dim": cand.state_dim, "op_counts_per_step": cand.ops_per_step(),
        "recurrence_spec": "Theorem 4, eqs (1)-(3): M_j^(h)(n), state (j<d, h<=k)",
        "enclosure": {"eps": _s(eps), "N": N, "S_N": _s(S), "J_N": _s(J), "lo": _s(res["lo"]), "hi": _s(res["hi"]),
                      "value": _s(res["value"]), "method": res["method"]},
        "eval_seconds": res["eval_s"],
        "software": {"python": sys.version.split()[0], "platform": platform.platform()},
    }
    body = json.dumps({k: v for k, v in cert.items() if k not in ("eval_seconds", "software")}, sort_keys=True)
    cert["sha256"] = hashlib.sha256(body.encode()).hexdigest()
    return cert
