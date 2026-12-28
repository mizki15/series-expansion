"""Exact, finite search for reductions of a certified CSD candidate."""
from dataclasses import dataclass, replace
from fractions import Fraction as F
from math import gcd
from .evaluate import evaluate, Candidate
from .polynomial import (pcompose, pderiv, pmul, ppow, pscale, psub, ptrim,
                         nonconst_gcd, support)
from .recurrence import SparseMoments
from .certify import _bernstein


@dataclass
class Plan:
    candidate: Candidate
    path: tuple
    sparse: bool
    score: int
    dim: int

    @property
    def name(self):
        return "/".join(self.path + (("blocks",) if self.sparse else ())) or "raw"

    def run(self, eps, **kw):
        return evaluate(self.candidate, eps, sparse=self.sparse, **kw)


def _transfer(c, factor, alpha, a, b, p):
    # All maps cover [0,1] and preserve weighted mass. Keep exact bounds.
    return replace(c, kappa=c.kappa*factor, alpha=alpha, A=ptrim(a), B=ptrim(b),
                   P=ptrim(p), AP=pmul(a,p), r=psub([1],pmul(b,p)))


def _outer(f, h, weight=(1,)):
    """Solve f = weight * Q(h) by triangular elimination, or return None."""
    if f == [0]:
        return [F(0)]
    m, rem = divmod(len(f)-len(weight), len(h)-1)
    if rem or m < 0:
        return None
    powers = [ptrim(weight)]
    for _ in range(m):
        powers.append(pmul(powers[-1], h))
    q = [F(0)]*(m+1)
    for j in reversed(range(m+1)):
        if len(f) > len(powers[j]):
            return None
        if len(f) == len(powers[j]):
            q[j] = f[-1]/powers[j][-1]
            f = psub(f, pscale(powers[j], q[j]))
    return ptrim(q) if f == [0] else None


def _inner(b, g):
    # Monic H with H(0)=0. Terms below H^m cannot affect these g-1 coefficients.
    m = (len(b)-1)//g
    h = [F(0)]*g + [F(1)]
    for j in range(1,g):
        h[g-j] = (b[-1-j]/b[-1] - ppow(h,m)[-1-j])/m
    return pscale(h, 1/sum(h)) if sum(h) else None


def _children(c):
    d = c.d
    if d < 2:
        return
    js = support(c.A)
    g0 = gcd(nonconst_gcd(c.B), nonconst_gcd(c.P))
    if js:
        g0 = gcd(g0, *(j-js[0] for j in js))
    for g in range(2,g0+1):
        if g0 % g == 0:
            b = js[0] if js else 0
            yield f"power{g}", _transfer(c,F(1,g**(c.k+1)),(c.alpha+b)/g,
                                         c.A[b::g],c.B[::g],c.P[::g])
    if c.k or c.alpha.denominator != 1 or c.alpha < 1:
        return
    w = [F(0)]*(int(c.alpha)-1)+c.A
    if d%2 == 0 and 2*c.r[-2] == -d*c.r[-1]:
        def centered(p):
            return pcompose(p,[F(1,2),F(1,2)])
        b, p = centered(c.B), centered(c.P)
        if not any(b[1::2]+p[1::2]):
            yield "fold", _transfer(c,F(1,2),F(1,2),centered(w)[::2],b[::2],p[::2])
    # x -> 1-x followed by power or block reduction.
    if c.r[-2] == -d*c.r[-1]:
        def rev(p):
            return pcompose(p,[1,-1])
        if nonconst_gcd(rev(c.r)) > 1:
            yield "reverse", _transfer(c,1,F(1),rev(w),rev(c.B),rev(c.P))
    base = c.B if len(c.B)>1 else c.P
    for g in range(2,min(len(base),len(w)+1)):
        if (len(base)-1)%g or (len(c.P)-1)%g or len(w)%g:
            continue
        h = _inner(base,g)
        if h is None or not any(h[1:-1]):
            continue
        dh = pderiv(h)
        if min(_bernstein(dh)) < 0:
            continue
        a,b,p = _outer(w,h,dh), _outer(c.B,h), _outer(c.P,h)
        if None not in (a,b,p):
            yield "poly("+",".join(map(str,h))+")", _transfer(c,1,F(1),a,b,p)


def plans(c):
    """Enumerate distinct representations. Each reduction lowers degree except reverse."""
    queue = [((),c)]
    seen = set()
    for path,t in queue:
        key = (t.alpha,t.kappa,tuple(t.A),tuple(t.B),tuple(t.P))
        if key in seen:
            continue
        seen.add(key)
        yield Plan(t,path,False,sum(t.ops_per_step().values()),t.state_dim)
        if nonconst_gcd(t.r)>1:
            a,p = support(t.A),support(t.AP)
            rec = SparseMoments(t.r,t.alpha,t.k,a+p)
            cost = sum(rec.ops_per_step(len(a),len(p)).values())
            yield Plan(t,path,True,cost,rec.state_dim)
        for label,child in _children(t):
            queue.append((path+(label,),child))


def discover(c):
    """Minimize modeled work per step. Prefer dense evaluation in ties."""
    return min(plans(c),key=lambda p:(p.score,p.sparse,len(p.path)))
