"""Independent verifier.  Shares no code with the search/evaluation engine except
Python's Fraction: ranges are re-derived by sympy real-root isolation, the series and
J_N are recomputed by direct polynomial expansion (not by the moment recurrence)."""
from fractions import Fraction
from math import factorial
import sympy as sp

x = sp.symbols("x")


def _poly(coeffs):
    return sp.Poly([sp.Rational(str(c)) for c in reversed(coeffs)], x, domain="QQ")


def _range_bounds(p, prec=sp.Rational(1, 10**40)):
    """Rigorous [lo, hi] enclosing p([0,1]) via isolation of the critical points."""
    dp = p.diff(x)
    pts = [sp.Rational(0), sp.Rational(1)]
    vals = [p.eval(0), p.eval(1)]
    lo = hi = None
    lo, hi = min(vals), max(vals)
    if dp.degree() >= 1:
        for (a, b), _ in dp.intervals(inf=0, sup=1, eps=prec):
            a, b = sp.Rational(a), sp.Rational(b)
            # |p(t) - p(a)| <= max|p'| (b - a) on [a,b]; bound max|p'| by sum |coeff|
            Lp = sum(abs(c) for c in dp.all_coeffs())
            pa = p.eval(a)
            lo, hi = min(lo, pa - Lp * (b - a)), max(hi, pa + Lp * (b - a))
    return lo, hi


def _moment(alpha, j, h):
    return Fraction(factorial(h)) / (alpha + j) ** (h + 1)


def verify_certificate(cert):
    msgs = []
    I = cert["integral"]
    F = Fraction
    kappa, alpha, k = F(I["kappa"]), F(I["alpha"]), int(I["log_power"])
    A = [F(c) for c in I["A"]]; B = [F(c) for c in I["B"]]
    P = [F(c) for c in cert["P"]]; r = [F(c) for c in cert["residual"]]
    # 1. identity r = 1 - B P
    BP = [F(0)] * (len(B) + len(P) - 1)
    for i, b in enumerate(B):
        for j, pc in enumerate(P):
            BP[i + j] += b * pc
    one_minus = [1 - BP[0]] + [-c for c in BP[1:]]
    while len(one_minus) > 1 and one_minus[-1] == 0:
        one_minus.pop()
    if one_minus != r:
        msgs.append("residual identity r = 1 - B P fails")
    # 2. positivity / range of B, sign of A
    Bp = _poly(B)
    m, M = F(cert["B_lower"]), F(cert["B_upper"])
    if Bp.count_roots(0, 1) != 0 or Bp.eval(0) <= 0:
        msgs.append("B has a zero on [0,1]")
    blo, bhi = _range_bounds(Bp)
    if not (0 < m <= blo and bhi <= M):
        msgs.append("B range bounds not verified")
    Ap = _poly(A)
    alo, _ = _range_bounds(Ap)
    if alo < 0:
        msgs.append("A not verified non-negative")
    # 3. residual bound
    q = F(cert["q_upper"])
    rlo, rhi = _range_bounds(_poly(r))
    if not (max(-rlo, rhi) <= q < 1):
        msgs.append("uniform residual bound q_upper not verified")
    # 4. recompute S_N, J_N by direct expansion
    E = cert["enclosure"]
    N = int(E["N"])
    AP = [F(0)] * (len(A) + len(P) - 1)
    for i, a in enumerate(A):
        for j, pc in enumerate(P):
            AP[i + j] += a * pc
    rn = [F(1)]
    S = F(0)
    for n in range(N + 1):
        if n == N:
            J = kappa * sum(a * c * _moment(alpha, i + l, k) for i, a in enumerate(A) for l, c in enumerate(rn) if a and c)
            break
        S += kappa * sum(a * c * _moment(alpha, i + l, k) for i, a in enumerate(AP) for l, c in enumerate(rn) if a and c)
        new = [F(0)] * (len(rn) + len(r) - 1)
        for i, a in enumerate(rn):
            for j, b in enumerate(r):
                new[i + j] += a * b
        rn = new
    if S != F(E["S_N"]) or J != F(E["J_N"]):
        msgs.append("S_N or J_N mismatch")
    lo, hi = F(E["lo"]), F(E["hi"])
    if E["method"] == "posterior":
        if N % 2:
            msgs.append("posterior bound needs even N")
        if not (lo <= S + J / M and S + J / m <= hi):
            msgs.append("posterior enclosure not implied by Theorem 3")
    elif E["method"] == "prior":
        U = kappa / m * sum(a * _moment(alpha, j, k) for j, a in enumerate(A))
        rad = U * q ** N
        if not (lo <= S - rad and S + rad <= hi):
            msgs.append("prior enclosure not implied by Theorem 2")
    else:
        msgs.append("unknown method")
    if hi - lo > 2 * F(E["eps"]):
        msgs.append("enclosure wider than 2 eps")
    return (not msgs), msgs
