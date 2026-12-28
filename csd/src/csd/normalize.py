"""Normalized integral specifications  C = kappa int_0^1 x^{alpha-1} (-log x)^k A(x)/B(x) dx."""
from dataclasses import dataclass, field
from fractions import Fraction as F
from typing import Callable
import mpmath


@dataclass
class IntegralSpec:
    name: str
    kappa: F
    alpha: F
    k: int
    A: list
    B: list
    reference: Callable = field(repr=False)
    note: str = ""


def _spec(name, kappa, alpha, k, A, B, ref, note=""):
    return IntegralSpec(name, F(kappa), F(alpha), k, [F(a) for a in A], [F(b) for b in B], ref, note)


CONSTANTS = {
    "pi": _spec("pi", 2, F(1, 2), 0, [1], [1, 1], lambda: mpmath.pi, "x=t^2 in int dt/(1+t^2)"),
    "log2": _spec("log2", 1, 1, 0, [1], [1, 1], lambda: mpmath.log(2)),
    "catalan": _spec("catalan", F(1, 4), F(1, 2), 1, [1], [1, 1], lambda: mpmath.catalan),
    "zeta2": _spec("zeta2", 2, 1, 1, [1], [1, 1], lambda: mpmath.zeta(2), "eta(2) = zeta(2)/2"),
    "zeta3": _spec("zeta3", F(2, 3), 1, 2, [1], [1, 1], lambda: mpmath.zeta(3)),
    "zeta5": _spec("zeta5", F(2, 45), 1, 4, [1], [1, 1], lambda: mpmath.zeta(5)),
    "pi_3sqrt3": _spec("pi_3sqrt3", 1, 1, 0, [1], [1, 1, 1], lambda: mpmath.pi / (3 * mpmath.sqrt(3))),
}


def arctan_spec(t):
    t = F(t)
    return _spec(f"arctan({t})", t / 2, F(1, 2), 0, [1], [1, t * t],
                 lambda: mpmath.atan(mpmath.mpf(t.numerator) / t.denominator))


def log_spec(a):
    a = F(a)
    return _spec(f"log({a})", a - 1, 1, 0, [1], [1, a - 1],
                 lambda: mpmath.log(mpmath.mpf(a.numerator) / a.denominator))


def zeta_spec(s):
    """zeta(s) = 1/((1-2^{1-s})(s-1)!) int (-log x)^{s-1}/(1+x) dx."""
    from math import factorial
    kappa = F(1) / ((1 - F(2) ** (1 - s)) * factorial(s - 1))
    return _spec(f"zeta{s}", kappa, 1, s - 1, [1], [1, 1], lambda: mpmath.zeta(s))


def poly_spec(name, B):
    """C = int_0^1 dx / B(x); reference by mpmath quadrature (test use only)."""
    Bq = [F(b) for b in B]
    def ref():
        f = lambda x: 1 / mpmath.polyval([mpmath.mpf(c.numerator) / c.denominator for c in reversed(Bq)], x)
        return mpmath.quad(f, [0, 1])
    return _spec(name, 1, 1, 0, [1], Bq, ref)
