"""Polynomials with exact rational coefficients, stored in ascending order."""
from fractions import Fraction
from math import gcd


def Q(x):
    if isinstance(x, Fraction):
        return x
    return Fraction(x)


def ptrim(p):
    p = [Q(c) for c in p]
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p if p else [Fraction(0)]


def pdeg(p):
    p = ptrim(p)
    return -1 if (len(p) == 1 and p[0] == 0) else len(p) - 1


def padd(a, b):
    n = max(len(a), len(b))
    return ptrim([(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)])


def pscale(a, c):
    c = Q(c)
    return ptrim([c * x for x in a])


def psub(a, b):
    return padd(a, pscale(b, -1))


def pmul(a, b):
    a, b = ptrim(a), ptrim(b)
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return ptrim(out)


def ppow(a, n):
    out = [Fraction(1)]
    for _ in range(n):
        out = pmul(out, a)
    return out


def peval(p, x):
    acc = 0
    for c in reversed(p):
        acc = acc * x + c
    return acc


def pderiv(p):
    p = ptrim(p)
    return ptrim([i * p[i] for i in range(1, len(p))]) if len(p) > 1 else [Fraction(0)]


def pcompose(p, q):
    out = [Fraction(0)]
    for c in reversed(ptrim(p)):
        out = padd(pmul(out, q), [c])
    return out


def support(p):
    return [i for i, c in enumerate(ptrim(p)) if c != 0]


def nonconst_gcd(p):
    """gcd of exponents >= 1 with non-zero coefficient (0 if p is constant)."""
    g = 0
    for i in support(p):
        if i >= 1:
            g = gcd(g, i)
    return g


def to_str(p, var="x"):
    terms = []
    for i, c in enumerate(ptrim(p)):
        if c == 0:
            continue
        mono = "" if i == 0 else (var if i == 1 else f"{var}^{i}")
        terms.append(f"({c})" + (f"*{mono}" if mono else ""))
    return " + ".join(terms) if terms else "0"
