"""Equal-degree moment dimensions and signed rational-radius specializations."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from math import lcm
from .hyperclass import signature, moment_dimension
from .space import Span, axpy, clean


def function_dimension(specs):
    """All polynomial moments modulo rational functions, (alpha,beta,scale)."""
    @dataclass(frozen=True)
    class Block:
        alpha: tuple
        beta: tuple
        scale: F

    groups = defaultdict(list)
    for a,b,c in specs:
        s = Block(tuple(map(F,a)),tuple(map(F,b)),F(c))
        if len(s.alpha)!=len(s.beta) or not s.scale or any(
                x<=0 for x in s.alpha+s.beta):
            raise ValueError("expected equal degrees, positive parameters, nonzero scale")
        groups[signature(s)].append(s)
    return sum(moment_dimension(g) for g in groups.values())


def signed_poles(x,specs):
    """Coordinates and all relations of sum (sign*x^m)^n/(n+r/m+j).

    Input tuples (m,sign,r,j). Key 0 denotes 1, input labels start at 1.
    """
    x = F(x)
    specs = list(specs)
    if not 0<x<1:
        raise ValueError("expected rational 0<x<1")
    for spec in specs:
        m,s,r,j = spec
        if not (all(type(k) is int for k in spec) and m>0 and s in (-1,1)
                and 1<=r<=m and j>=0):
            raise ValueError("invalid pole")
    N = lcm(*(m if s==1 else 2*m for m,s,r,j in specs))
    h = {}
    if x==F(1,2) and N%6==0:
        h = {k:(1,-3,-2,-3,1,0)[(k-1)%6] for k in range(1,N+1)}
    sp = Span()
    sp.add({0:F(1)},0)
    coords,rels = [],[]
    for i,(m,s,r,j) in enumerate(specs,1):
        z = s*x**m
        factor = z**(-j)
        v = {k:factor*m*x**(-r)*s**((k-r)//m) for k in range(r,N+1,m)}
        v[0] = -factor*sum(z**k/(k+F(r,m)) for k in range(j))
        v = clean(axpy(v,-v.get(1,0),h))
        coords.append(v)
        if not sp.add(v,i):
            rem,coefs = sp.reduce(v)
            if rem:
                raise ArithmeticError("inconsistent reduction")
            rels.append(axpy({i:F(1)},-1,coefs))
    return coords,rels
