"""Finite-state moment recurrence (Theorem 4) and a direct reference evaluator.

M_j^{(h)}(n) = int_0^1 x^{alpha+j-1} (-log x)^h r(x)^n dx.
"""
from fractions import Fraction
from math import factorial
from .polynomial import ptrim, pdeg, peval, ppow


def initial_moment(alpha, j, h):
    return Fraction(factorial(h)) / (Fraction(alpha) + j) ** (h + 1)


def direct_moment(r, alpha, h, j, n):
    rn = ppow(ptrim(r), n)
    return sum(c * initial_moment(alpha, j + i, h) for i, c in enumerate(rn) if c)


def identity(x):
    return x


class MomentRecurrence:
    """State V_n = (M_j^{(h)}(n))_{0<=j<d, 0<=h<=k}; d(k+1) persistent values."""

    def __init__(self, r, alpha, k, max_index, conv=identity):
        self.r = ptrim(r)
        self.d = pdeg(self.r)
        self.alpha = Fraction(alpha)
        self.k = k
        self.n = 0
        self.conv = conv
        self.Lstar = max(max_index, 2 * self.d - 1 if self.d >= 1 else 0)
        self.rc = [conv(c) for c in self.r]
        if self.d >= 1:
            self.V = [[conv(initial_moment(alpha, j, h)) for j in range(self.d)] for h in range(k + 1)]
            self.r1 = conv(peval(self.r, 1))
            self.r1pow = self.r1  # r(1)^(n+1)
        else:
            self.base = [[conv(initial_moment(alpha, j, h)) for j in range(self.Lstar + 1)] for h in range(k + 1)]
            self.r0 = conv(self.r[0])
            self.r0pow = conv(Fraction(1))

    @property
    def state_dim(self):
        return max(self.d, 0) * (self.k + 1) if self.d >= 1 else 0

    def moments(self):
        """All M_j^{(h)}(n), j = 0..Lstar, at the current n."""
        if self.d < 1:
            return [[self.r0pow * b for b in row] for row in self.base]
        d, k, n, rc, conv = self.d, self.k, self.n, self.rc, self.conv
        M = [list(row) for row in self.V]
        for j in range(self.Lstar - d + 1):
            coef = [conv(self.alpha + j + (n + 1) * i) for i in range(d + 1)]
            for h in range(k + 1):
                if h == 0:
                    rhs = self.r1pow
                else:
                    Mp = M[h - 1]
                    rhs = h * sum(rc[i] * Mp[j + i] for i in range(d + 1))
                Mh = M[h]
                for i in range(d):
                    rhs = rhs - coef[i] * rc[i] * Mh[j + i]
                Mh.append(rhs / (coef[d] * rc[d]))
        return M

    def advance(self, M):
        if self.d < 1:
            self.r0pow = self.r0pow * self.r0
        else:
            d, rc = self.d, self.rc
            self.V = [[sum(rc[i] * row[j + i] for i in range(d + 1)) for j in range(d)] for row in M]
            self.r1pow = self.r1pow * self.r1
        self.n += 1


def op_counts_per_step(d, k, Lstar, LA, L):
    """Deterministic arithmetic counts of one step (expand + advance + two dot products)."""
    if d < 1:
        cnt = (k + 1) * (Lstar + 1)
        return {"mul": cnt + LA + L + 2, "add": LA + L, "div": 0}
    new = Lstar - d + 1
    mul = add = div = 0
    for h in range(k + 1):
        mul += new * (2 * d + 1)      # coef*rc*M terms and denominator
        add += new * d
        div += new
        if h > 0:
            mul += new * (d + 2)
            add += new * d
    mul += (k + 1) * d * (d + 1)       # advance
    add += (k + 1) * d * d
    mul += (LA + 1) + (L + 1) + 2      # J_n and t_n dot products (+ kappa)
    add += LA + L + 1
    return {"mul": mul, "add": add, "div": div}

class SparseMoments:
    """Thm 5. Only the requested top-order moments are materialized."""
    def __init__(self, r, alpha, k, indices, conv=identity):
        from math import gcd
        self.g = gcd(*(i for i, c in enumerate(r) if i and c)) or 1
        self.scale = conv(Fraction(1, self.g ** (k + 1)))
        self.k = k
        groups = {}
        for j in sorted(set(indices)):
            groups.setdefault(j % self.g, []).append(j)
        self.blocks = []
        for js in groups.values():
            # Absorb the first requested exponent, even when it exceeds g.
            pairs = [(j, (j - js[0]) // self.g) for j in js]
            block = MomentRecurrence(r[::self.g], (Fraction(alpha) + js[0]) / self.g,
                                     k, pairs[-1][1], conv)
            self.blocks.append((block, pairs))

    @property
    def state_dim(self):
        return sum(b.state_dim for b, _ in self.blocks)

    def moments(self):
        return [b.moments() for b, _ in self.blocks]

    def project(self, rows):
        return {j: self.scale * m[self.k][i]
                for (_, pairs), m in zip(self.blocks, rows) for j, i in pairs}

    def advance(self, rows):
        for (b, _), m in zip(self.blocks, rows):
            b.advance(m)

    def ops_per_step(self, na, nap):
        # Same two-dot-product convention as op_counts_per_step.
        total = dict(mul=na + nap + 2, add=max(0, na-1) + max(0, nap-1) + 1, div=0)
        for b, pairs in self.blocks:
            ops = op_counts_per_step(b.d, b.k, b.Lstar, 0, 0)
            total["mul"] += ops["mul"] - 4 + len(pairs)
            total["add"] += ops["add"] - 1
            total["div"] += ops["div"]
        return total
