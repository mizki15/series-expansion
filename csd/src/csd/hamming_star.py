"""Radius-one closed neighborhoods in H(n,q), n >= m-1, by binary ideals."""
from fractions import Fraction
from functools import lru_cache
from math import comb


def _positive(m):
    if type(m) is not int or m < 1:
        raise ValueError("m must be a positive integer")


def digit_sum(m):
    """Number of edges in the initial binary segment [0,m)."""
    _positive(m)
    total = 0
    while m:
        k = m.bit_length() - 1
        m -= 1 << k
        total += (k * (1 << k)) // 2 + m
    return total


def _ideals(m):
    # The active bits form an initial segment, up to relabeling.
    def extend(p, candidates):
        if len(p) == m:
            yield p
            return
        for x in candidates:
            child = p | {x}
            new = {y for y in candidates if y > x}
            for b in bits:
                y = x | b
                if y > x and all(y ^ a in child for a in bits if y & a):
                    new.add(y)
            yield from extend(child, new)

    for n in range(m):
        bits = [1 << i for i in range(n)]
        if n < 2 and m > n + 1:
            continue
        yield from extend({0, *bits}, {x | y for x in bits for y in bits if x < y})


@lru_cache(maxsize=32, typed=True)
def profile(m):
    """Return (edges, best collision count, witness masks) by edge count.

    Exponential enumeration intended for small m. No q**n allocation.
    """
    _positive(m)
    best = {}
    for p in _ideals(m):
        e = sum(x.bit_count() for x in p)
        n = max(p).bit_length()
        outside = {x | (1 << i) for x in p for i in range(n)} - p
        c = n*m - 2*e - len(outside)
        if e not in best or best[e][0] < c:
            best[e] = c, tuple(sorted(p))
    return tuple((e, *best[e]) for e in sorted(best))


def threshold(m):
    """Real crossing value, including ties. None means always optimal."""
    _positive(m)
    return min((Fraction(comb(m-1, 2)-c, e-m+1)
                for e, c, _ in profile(m) if e >= m), default=None)


def minimum(n, q, m):
    """Exact minimum and a binary witness (integer masks, padded with zeros)."""
    _positive(m)
    if type(n) is not int or type(q) is not int or n < m-1 or q < 2:
        raise ValueError("require integer n >= m-1 and integer q >= 2")
    return min((m*(1+n*(q-1))-q*e-c, p) for e, c, p in profile(m))
