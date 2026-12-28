"""Binary degree-one BBP ranks and proof certificate. See research_e21_e22.md."""
from math import gcd, isqrt, lcm
from functools import lru_cache
from .space import Span
from fractions import Fraction as F

def chi(a):
    return 1 if a%8 in (1,7) else -1

def roots(N):
    return [(d,a) for d in (1,2,4,8,12,24,40) if N%d==0
            for a in range(d) if gcd(d,a)==1 and (d<24 or chi(a)==1)]

def valuations(S):
    yield [1]*len(S)
    for b in (1,3):
        yield [int(d==4 and a==b)*2+int(d==12 and -a%4==b) for d,a in S]
    for b in (3,5):
        yield [int(d==8 and a==b)*4+int(d==40 and 5*a%8==b) for d,a in S]

# Candidate witnesses. verify() checks them independently.
REL = [
    {0: 1, 1: 1, 4: -1, 7: -1},
    {0: -1, 1: -1, 3: 2, 4: 4, 8: -2, 9: -2},
    {0: 1, 1: 1, 2: 3, 3: 3, 4: 4, 8: -6, 10: -6},
    {0: 8, 1: 8, 2: 3, 3: -3, 4: -16, 8: 6, 11: -6},
    {0: 1, 1: 1, 4: 4, 12: -3, 13: -3},
    {0: 1, 1: 1, 12: -1, 14: -1},
    {0: 2, 1: 2, 4: -4, 12: 3, 15: -3},
    {0: 3, 1: 3, 4: 54, 5: 5, 6: 15, 16: -20, 17: -20, 18: -20, 19: -20},
    {0: 1, 1: 1, 4: 4, 5: 1, 6: 1, 16: -2, 17: -2, 18: -2, 20: -2},
    {0: 19, 1: 19, 4: -38, 5: 5, 6: -5, 18: 20, 21: -20},
    {0: 17, 1: 17, 4: -34, 5: -5, 6: 5, 17: 20, 22: -20},
    {0: 11, 1: 11, 4: -22, 5: 5, 6: -5, 16: 20, 23: -20},
]
COLS = [0, 1, 2, 3, 4, 5, 6, 8, 12, 16, 17, 18]
ROWS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 21]


S = roots(120)
ANGLES = [120*a//d for d,a in S]
UNITS = [j for j in range(120) if gcd(j,120)==1]
B = 10**45


def check(ok):
    if not ok:
        raise ArithmeticError("invalid certificate")


def polydiv(a,b):
    q = [0]*(len(a)-len(b)+1)
    a = a[:]
    for i in reversed(range(len(q))):
        q[i] = a.pop()
        for j,c in enumerate(b[:-1]):
            a[i+j] -= q[i]*c
    check(not any(a))
    return q


@lru_cache(None)
def cyclo(n):
    p = [-1]+[0]*(n-1)+[1]
    for d in range(1,n):
        if n%d==0:
            p = polydiv(p,cyclo(d))
    return p


def group_ring_mul(p,shifts):
    return [sum(c*p[(i-k)%120] for k,c in shifts) for i in range(120)]


def exact_product(row):
    # In Z[X]/(Phi_120), twice the argument is 2-(X^15+X^-15)X^a.
    def side(sign):
        p = [1]+[0]*119
        for i,c in row.items():
            for _ in range(abs(c)):
                a = ANGLES[i]
                shifts = [(0,2)]
                if c*sign>0:
                    shifts.extend([(a+15,-1),(a-15,-1)])
                p = group_ring_mul(p,shifts)
        return p
    polydiv([u-v for u,v in zip(side(1),side(-1))],cyclo(120))


@lru_cache(None)
def trig():
    # cos/sin(18 - 15 degrees), rounded down at each square root.
    r2,r5,r6 = (isqrt(j*B*B) for j in (2,5,6))
    u,v = isqrt(10*B*B+2*r5*B),r5-B
    x,y = r6+r2,r6-r2
    c,s = (u*x+v*y)//(16*B),(v*x-u*y)//(16*B)
    a,b = B,0
    out = []
    for _ in range(120):
        out.append((a,b))
        a,b = (a*c-b*s)//B,(a*s+b*c)//B
    return out


@lru_cache(None)
def logs(k):
    # Principal log by its absolutely convergent power series.
    x,y = 0,0
    for n in range(1,221):
        a,b = trig()[n*k%120]
        if n%2:
            r = isqrt(2*B*B)
            a,b = a*r//(2*B),b*r//(2*B)
        d = n*2**(n//2)
        x -= a//d
        y -= b//d
    return F(x,B),F(y,B)


def verify():
    for row in REL:
        exact_product(row)
        check(sum(abs(c) for c in row.values())<1000)
        check(abs(sum(c*logs(ANGLES[i])[1] for i,c in row.items()))<1)
    sp = Span()
    for j,row in enumerate(REL):
        check(sp.add(row,j))
    M = list(valuations(S))
    for v in M:
        for row in REL:
            check(sum(v[i]*c for i,c in row.items())==0)
    M.extend([logs((j*a+(60 if chi(j)<0 else 0))%120)[0] for a in ANGLES]
             for j in UNITS if j<60)
    M.append([logs(a)[1] for a in ANGLES])
    basis = Span()
    for i in ROWS:
        check(basis.add({k:M[i][k] for k in COLS if M[i][k]},i))
    norms = []
    for k in COLS:
        rem,c = basis.reduce({k:1})
        check(not rem)
        norms.append(sum(map(abs,c.values())))
    check(len(COLS)==len(ROWS)==len(S)-len(REL) and max(norms)<1000)
    return {"roots":len(S),"relations":len(REL),"minor":len(COLS),
            "inverse_norm_ceiling":int(max(norms))+1}


def equations():
    # Sparse equations cutting out the relation space in log coordinates.
    for i in COLS:
        row = {i:F(1)}
        for rel in REL:
            j, = set(rel)-set(COLS)
            if i in rel:
                row[j] = -F(rel[i],rel[j])
        yield row


def kernel(rows,n):
    sp = Span()
    for i,r in enumerate(rows):
        sp.add(r,i)
    for j in sorted(set(range(n))-set(sp.rows)):
        v = {j:F(1)}
        for p,(w,_) in reversed(list(sp.rows.items())):
            t = -sum(c*v.get(i,0) for i,c in w.items())
            if t:
                v[p] = t
        yield v


@lru_cache(None)
def relations(length,rational=True):
    """Relations on log coordinates (indices in S); rational=True takes Galois core."""
    if length<=0 or length%2:
        raise ValueError("positive even length required")
    rows = [{i:1} for i,(d,_) in enumerate(S) if length%d]
    for u in (UNITS if rational else [1]):
        perm = [ANGLES.index((u*a+(60 if chi(u)<0 else 0))%120) for a in ANGLES]
        for row in equations():
            rows.append({perm[i]:c for i,c in row.items()})
    return tuple(kernel(rows,len(S)))


def defects(n):
    """(algebraic, rational) nullities of length n, base 2^(n/2), degree 1."""
    if n<=0 or n%2:
        raise ValueError("positive even length required")
    a,b,c,d = [int(n%k==0) for k in (8,12,24,40)]
    return a+2*b+4*c+5*d, a+b+3*c+2*d


def primitive(row):
    den = lcm(*(v.denominator for v in row))
    ints = [int(den*v) for v in row]
    g = gcd(*ints)
    if not g:
        return ints
    if next(x for x in ints if x)<0:
        g = -g
    return [x//g for x in ints]


@lru_cache(None)
def trace(k):
    return sum(d*cyclo_mobius(120//d) for d in range(1,121) if 120%d==0 and k%d==0)


def cyclo_mobius(n):
    if n==1:
        return 1
    return -sum(cyclo_mobius(i) for i in range(1,n) if n%i==0)


def binary_basis(n):
    """Integer BBP zero relations via the trace of inverse Fourier vectors."""
    rows = relations(n,True)
    sp = Span()
    out = []
    for row in rows:
        for j in range(32):
            v = []
            for r in range(1,n+1):
                def tr(k):
                    return trace(k) if r%2==0 else trace(k+15)+trace(k-15)
                t = sum(a*tr(j+ANGLES[i]*r) for i,a in row.items())
                v.append(F(t,2**((r+1)//2)))
            w = primitive(v)
            if sp.add({i:x for i,x in enumerate(w) if x},len(out)):
                out.append(w)
                if len(out)==len(rows):
                    return out
    check(len(out)==len(rows))
    return out

