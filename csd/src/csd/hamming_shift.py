"""Shifted binary complexes. Exact support lines for the sparse Hamming problem."""
from fractions import Fraction
from functools import lru_cache
from math import comb

from .hamming_star import digit_sum


@lru_cache(maxsize=16384)
def _parents(x):
    # Remove bit zero, or slide a set bit one place to the right.
    return tuple(([x-1] if x & 1 else []) +
                 [x-(1 << i) for i in range(x.bit_length()-1) if (x >> i) & 3 == 2])


@lru_cache(maxsize=16384)
def _children(x):
    return tuple(([x+1] if not x & 1 else []) +
                 [x+(1 << i) for i in range(x.bit_length()) if (x >> i) & 3 == 1])


def scan(limit):
    """Return max C by (size, edges) and shifted ideal counts through limit."""
    if type(limit) is not int or limit < 1:
        raise ValueError("positive integral limit required")
    selected = set()
    out = [{} for _ in range(limit+1)]
    counts = [0]*(limit+1)

    def visit(frontier, e, weight):
        for j, x in enumerate(frontier):
            selected.add(x)
            m = len(selected)
            counts[m] += 1
            edges = e+x.bit_count()
            w = weight+x.bit_length()
            c = w-2*edges+m-1
            out[m][edges] = max(c, out[m].get(edges, -1))
            if m < limit:
                rest = frontier[j+1:] + [y for y in _children(x)
                                         if all(v in selected for v in _parents(y))]
                visit(sorted(rest), edges, w)
            selected.remove(x)

    visit([0], 0, 0)
    return out, counts


def certificate(limit):
    """Verify strict gaps between endpoint scores and all intermediate slopes."""
    profiles, counts = scan(limit)
    for m in range(4, limit+1):
        p = profiles[m]
        top = digit_sum(m)
        star = comb(m-1, 2)
        expected = sum(i.bit_length() for i in range(m))-2*top+m-1
        if (min(p), max(p), p.get(m-1), p.get(top)) != (m-1, top, star, expected):
            raise ArithmeticError(("endpoint", m))
        crossing = Fraction(star-expected, top-m+1)
        gaps = [(top-e)*crossing+expected-c for e, c in p.items() if m <= e < top]
        if gaps and min(gaps) <= 0:
            raise ArithmeticError(("intermediate", m, min(gaps)))
        yield m, counts[m], crossing, min(gaps, default=None)
