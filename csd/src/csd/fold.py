"""Exact reflection reduction for polynomial weights on [0,1]."""
from fractions import Fraction as F
from .evaluate import make_candidate
from .polynomial import pcompose, ptrim


def fold_symmetric(c):
    """Return the equivalent candidate in y=(2x-1)^2, preserving S_N and J_N."""
    if c.k != 0 or c.alpha < 1 or c.alpha.denominator != 1:
        raise ValueError("requires k=0 and positive integral alpha")
    def centered(p):
        return pcompose(p, [F(1,2), F(1,2)])

    b, p = centered(c.B), centered(c.P)
    if any(b[1::2]) or any(p[1::2]):
        raise ValueError("B and P must be invariant under x -> 1-x")
    w = centered([0]*(int(c.alpha)-1) + c.A)
    return make_candidate(c.kappa/2, F(1,2), 0, ptrim(w[::2]), b[::2], p[::2])
