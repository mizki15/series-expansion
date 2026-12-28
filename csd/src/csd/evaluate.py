"""Candidate construction, prior/posterior enclosures (Theorems 1-3) and adaptive evaluation."""
import time
from dataclasses import dataclass, field
from fractions import Fraction
from .polynomial import ptrim, pdeg, pmul, psub
from .certify import certify_positive, uniform_norm, bound_min
from .recurrence import MomentRecurrence, SparseMoments, initial_moment, op_counts_per_step

DEFAULT_TOL = Fraction(1, 10**40)


@dataclass
class Candidate:
    kappa: Fraction
    alpha: Fraction
    k: int
    A: list
    B: list
    P: list
    r: list = field(default_factory=list)
    AP: list = field(default_factory=list)
    B_lower: Fraction = None
    B_upper: Fraction = None
    q_lower: Fraction = None
    q_upper: Fraction = None
    U: Fraction = None

    @property
    def d(self):
        return pdeg(self.r)

    @property
    def state_dim(self):
        return self.d * (self.k + 1) if self.d >= 1 else 0

    def ops_per_step(self):
        d = self.d
        LA, L = len(self.A) - 1, len(self.AP) - 1
        Lstar = max(LA, L, 2 * d - 1 if d >= 1 else 0)
        return op_counts_per_step(d, self.k, Lstar, LA, L)


def make_candidate(kappa, alpha, k, A, B, P, tol=DEFAULT_TOL):
    A, B, P = ptrim(A), ptrim(B), ptrim(P)
    if pdeg(A) >= 0 and bound_min(A, 0, 1, tol)[0] < 0:
        raise ValueError("A must be non-negative on [0,1]")
    mb = certify_positive(B, tol)
    if mb is None:
        raise ValueError("B is not certified positive on [0,1]")
    m, M = mb
    r = psub([Fraction(1)], pmul(B, P))
    ql, qu = uniform_norm(r, tol)
    # round the certified bound outward to 25 decimals: short certificates, slack for verifiers
    S = 10**25
    qu = Fraction(-((-qu.numerator * S) // qu.denominator), S) if qu > 0 else qu
    U = Fraction(kappa) / m * sum(a * initial_moment(alpha, j, k) for j, a in enumerate(A))
    return Candidate(Fraction(kappa), Fraction(alpha), k, A, B, P, r, pmul(A, P), m, M, ql, qu, U)


def partial_sums(cand, N):
    """Exact (S_N, J_N)."""
    rec = MomentRecurrence(cand.r, cand.alpha, cand.k, max(len(cand.AP), len(cand.A)) - 1)
    S = Fraction(0)
    for n in range(N + 1):
        M = rec.moments()
        Mk = M[cand.k]
        if n == N:
            J = cand.kappa * sum(a * Mk[j] for j, a in enumerate(cand.A))
            return S, J
        S += cand.kappa * sum(c * Mk[j] for j, c in enumerate(cand.AP))
        rec.advance(M)


def _conv_for(backend):
    if backend == "fraction":
        return lambda x: x
    if backend == "mpq":
        import gmpy2
        return lambda x: gmpy2.mpq(x.numerator, x.denominator)
    raise ValueError(backend)


def evaluate(cand, eps, mode="adaptive", backend="fraction", max_terms=10**6, time_limit=None, trace=False, *, sparse=False):
    """Certified enclosure of C with width <= 2 eps.

    mode: 'adaptive' (posterior at even n, prior at all n), 'prior', 'posterior'.
    Returns dict with exact rational lo, hi, value (midpoint or S_N), N, method, timings.
    """
    if cand.q_upper >= 1:
        raise ValueError(f"convergence not certified: q_upper = {float(cand.q_upper)}")
    eps = Fraction(eps)
    conv = _conv_for(backend)
    t0 = time.perf_counter()
    kappa = conv(cand.kappa)
    Ac = [conv(a) for a in cand.A]
    APc = [conv(c) for c in cand.AP]
    Bl, Bu = conv(cand.B_lower), conv(cand.B_upper)
    U, q = conv(cand.U), conv(cand.q_upper)
    e = conv(eps)
    if sparse:
        a_terms = [(j, a) for j, a in enumerate(Ac) if a]
        p_terms = [(j, c) for j, c in enumerate(APc) if c]
        rec = SparseMoments(cand.r, cand.alpha, cand.k, [j for j, _ in a_terms + p_terms], conv)
    else:
        rec = MomentRecurrence(cand.r, cand.alpha, cand.k, max(len(cand.AP), len(cand.A)) - 1, conv)
    S = conv(Fraction(0))
    qpow = conv(Fraction(1))
    hist = []
    n = 0
    while n <= max_terms:
        M = rec.moments()
        Mk = rec.project(M) if sparse else M[cand.k]
        if mode in ("adaptive", "posterior") and n % 2 == 0:
            J = kappa * sum(a * Mk[j] for j, a in (a_terms if sparse else enumerate(Ac)))
            lo, hi = S + J / Bu, S + J / Bl
            if trace:
                hist.append((n, "post", hi - lo))
            if hi - lo <= 2 * e:
                return _result(lo, hi, (lo + hi) / 2, n, "posterior", t0, cand, rec)
        if mode in ("adaptive", "prior"):
            rad = U * qpow
            if trace:
                hist.append((n, "prior", 2 * rad))
            if rad <= e:
                return _result(S - rad, S + rad, S, n, "prior", t0, cand, rec)
        S = S + kappa * sum(c * Mk[j] for j, c in (p_terms if sparse else enumerate(APc)))
        rec.advance(M)
        qpow = qpow * q
        n += 1
        if time_limit and time.perf_counter() - t0 > time_limit:
            return {"status": "resource_limit", "N": n}
    return {"status": "resource_limit", "N": n}


def _result(lo, hi, val, n, method, t0, cand, rec):
    lo, hi, val = Fraction(lo), Fraction(hi), Fraction(val)
    ops = (rec.ops_per_step(sum(map(bool, cand.A)), sum(map(bool, cand.AP)))
           if isinstance(rec, SparseMoments) else cand.ops_per_step())
    return {"status": "ok", "lo": lo, "hi": hi, "value": val, "N": n, "method": method,
            "state_dim": rec.state_dim, "eval_s": time.perf_counter() - t0,
            "ops": {key: v * (n + 1) for key, v in ops.items()},
            "bits": max(lo.numerator.bit_length(), lo.denominator.bit_length())}
