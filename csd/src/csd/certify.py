"""Certified ranges of rational polynomials on intervals (Bernstein subdivision).

All quantities are exact rationals.  bound_max returns (L, U) with
L = a value attained by p at an exact rational point (so L <= max p) and
U >= max p (Bernstein enclosure), stopping once U - L <= tol.
"""
import heapq
from fractions import Fraction
from math import comb
from .polynomial import ptrim, pcompose, pscale

def _bernstein(q):
    n = len(q) - 1
    return [sum(Fraction(comb(k, i), comb(n, i)) * q[i] for i in range(k + 1)) for k in range(n + 1)]


def _split(b):
    """de Casteljau at t = 1/2: Bernstein coefficients of the two halves."""
    left, right, cur = [b[0]], [b[-1]], list(b)
    while len(cur) > 1:
        cur = [(cur[i] + cur[i + 1]) / 2 for i in range(len(cur) - 1)]
        left.append(cur[0])
        right.append(cur[-1])
    return left, right[::-1]


def bound_max(p, a=0, b=1, tol=Fraction(1, 10**30), max_boxes=10**6):
    p = ptrim(p)
    a, b = Fraction(a), Fraction(b)
    q = pcompose(p, [a, b - a])
    bern = _bernstein(q)
    L = max(bern[0], bern[-1])
    heap = [(-max(bern), 0, bern)]
    cnt = 1
    while heap:
        negU, _, bc = heap[0]
        U = -negU
        if U - L <= tol:
            return L, U
        heapq.heappop(heap)
        for child in _split(bc):
            L = max(L, child[0], child[-1])
            cu = max(child)
            if cu > L:
                cnt += 1
                heapq.heappush(heap, (-cu, cnt, child))
        if cnt > max_boxes:
            raise RuntimeError("bound_max: box budget exceeded")
    return L, L


def bound_min(p, a=0, b=1, tol=Fraction(1, 10**30)):
    """Return (lower bound of min, attained value >= min)."""
    L, U = bound_max(pscale(p, -1), a, b, tol)
    return -U, -L


def uniform_norm(p, tol=Fraction(1, 10**30), a=0, b=1):
    """(lower, upper) bounds for max_{[a,b]} |p|; lower is attained."""
    maxL, maxU = bound_max(p, a, b, tol)
    minLow, minAtt = bound_min(p, a, b, tol)
    return max(maxL, -minAtt), max(maxU, -minLow)


def certify_positive(B, tol=Fraction(1, 10**30), a=0, b=1):
    """Return (m, M) rationals with 0 < m <= min B and M >= max B on [a,b], or None."""
    lo, att = bound_min(B, a, b, tol)
    # refine until the lower bound is positive or positivity is refuted
    t = tol
    while lo <= 0 < att:
        t = min(t, att / 4)
        lo, att = bound_min(B, a, b, t)
    if lo <= 0:
        return None
    _, M = bound_max(B, a, b, tol)
    return lo, M
