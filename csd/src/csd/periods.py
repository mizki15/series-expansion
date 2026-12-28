"""Ranks of reflected Hurwitz products. See results/research_e23_e24.md."""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import comb, factorial, gcd, lcm

from .cyclorank import cyclo
from .space import Span, factors


def validate(block):
    if not block or any(type(q) is not int or type(s) is not int or q<3 or s<2
                        for q,s in block):
        raise ValueError("nonempty product of (modulus >=3, weight >=2) required")


def components(block):
    """Each component constrains one sign of a character."""
    validate(block)
    parts = []
    for q,s in block:
        keep = []
        for m,t in parts:
            if gcd(m,q)>2:
                q,s = lcm(q,m),s+t
            else:
                keep.append((m,t))
        parts = keep+[(q,s)]
    return tuple(sorted((m,t%2) for m,t in parts))


@lru_cache(None)
def primes(n):
    return tuple(sorted(set(factors(n))))


def phi(n):
    for p in primes(n):
        n = n//p*(p-1)
    return n


def overlap(parts):
    """Intersection at fixed weight. Only factor the first level's components."""
    d = gcd(*(lcm(*(m for m,_ in row)) for row in parts))
    ps = sorted({p for m,_ in parts[0] for p in primes(m) if d%p==0})
    size = d
    for p in ps:
        size = size//p*(p-1)
    pivots = {}
    for row in parts:
        for m,b in row:
            mask = sum(1<<i for i,p in enumerate(ps)
                       if m%p==0 and (p!=2 or d%4==m%4==0))
            while mask:
                k = mask.bit_length()-1
                if k not in pivots:
                    pivots[k] = mask,b
                    break
                u,v = pivots[k]
                mask,b = mask^u,b^v
            else:
                if b:
                    return 0
    return size >> len(pivots)


def ranks(blocks):
    """Q-dimension by total weight, via inclusion-exclusion."""
    groups = defaultdict(set)
    for block in blocks:
        c = components(block)
        groups[sum(s for _,s in block)].add(c)
    return {w:sum((-1)**(j+1)*overlap(t)
                  for j in range(1,len(g)+1) for t in combinations(sorted(g),j))
            for w,g in sorted(groups.items())}


@lru_cache(None)
def bern(n):
    if not n:
        return F(1)
    return -sum(comb(n+1,k)*bern(k) for k in range(n))/(n+1)


@lru_cache(None)
def reflected(q,s,a,M):
    """R(q,s,a)/(2*pi*i)^s in Q[X]/(X^M-1), X evaluated at exp(2*pi*i/M)."""
    out = [F(0)]*M
    for j in range(q):
        b = sum(comb(s,k)*bern(k)*F(j,q)**(s-k) for k in range(s+1))
        out[(-a*j*(M//q))%M] -= b/(q*factorial(s))
    return tuple(out)


def multiply(v,w):
    out = [F(0)]*len(v)
    for i,a in enumerate(v):
        if a:
            for j,b in enumerate(w):
                if b:
                    out[(i+j)%len(v)] += a*b
    return out


def coordinates(blocks):
    """Independent exact check for small levels. Labels are (block index,residues)."""
    for block in blocks:
        validate(block)
    M = lcm(*(q for block in blocks for q,_ in block))
    mod = cyclo(M)
    for i,block in enumerate(blocks):
        weight = sum(s for _,s in block)
        choices = [[a for a in range(1,(q+1)//2) if gcd(a,q)==1] for q,_ in block]
        for residues in product(*choices):
            v = [F(1)]+[F(0)]*(M-1)
            for (q,s),a in zip(block,residues):
                v = multiply(v,reflected(q,s,a,M))
            while len(v)>=len(mod):
                c = v.pop()
                for j,b in enumerate(mod[:-1]):
                    v[len(v)-len(mod)+1+j] -= c*b
            yield (i,residues),{(weight,j):c for j,c in enumerate(v) if c}


def classify(blocks):
    """Return exact dimension and a basis of rational dependencies."""
    sp = Span()
    rels = []
    for label,v in coordinates(blocks):
        if not sp.add(v,label):
            _,coeff = sp.reduce(v)
            rels.append({label:1,**{k:-a for k,a in coeff.items()}})
    return len(sp.rows),rels


def stuffle(block,residues):
    """Strict nested sums. A letter (q,a,s) means n=a mod q, denominator n^s."""
    validate(block)
    if len(block)!=len(residues):
        raise ValueError("one residue per factor")
    terms = {():1}
    for (q,s),a in zip(block,residues):
        if not 0<a<q or gcd(q,a)!=1:
            raise ValueError("expected unit residue")
        new = defaultdict(int)
        for word,c in terms.items():
            for b,sign in ((a,1),(q-a,(-1)**s)):
                for j in range(len(word)+1):
                    new[word[:j]+((q,b,s),)+word[j:]] += sign*c
                for j,(m,r,t) in enumerate(word):
                    g = gcd(q,m)
                    if (b-r)%g:
                        continue
                    h = (b-r)//g * pow(m//g,-1,q//g) % (q//g)
                    merged = (lcm(m,q),r+m*h,s+t)
                    new[word[:j]+(merged,)+word[j+1:]] += sign*c
        terms = {w:c for w,c in new.items() if c}
    return terms


def unit_lift(m,a,s,M):
    """H(m,a;s) in unit residues modulo a multiple M, including a=0."""
    if m<1 or M%m or s<2:
        raise ValueError("expected m dividing M and s>=2")
    g = gcd(m,a)
    d = m//g
    v = {(a//g)%d:F(1,g**s)}
    for p in factors(M//d):
        w = defaultdict(F)
        for r,c in v.items():
            if d%p==0:
                for j in range(p):
                    w[r+j*d] += c
                continue
            cycle = [r]
            while True:
                t = cycle[-1]*pow(p,-1,d)%d
                if t==r:
                    break
                cycle.append(t)
            z = F(1,p**s)
            for i,b in enumerate(cycle):
                for j in range(p):
                    k = b+j*d
                    if k%p:
                        w[k] += c*z**i/(1-z**len(cycle))
        v,d = dict(w),d*p
    return v


def bounds(inputs):
    """Q-rank bounds for sums of (coefficient, modulus, residue, weight).

    The lower bound uses the intersection with the reflected subspace,
    including cancellations between different inputs.
    """
    M = lcm(3 if all(m<=2 for row in inputs for _,m,_,_ in row) else 1,
            *(m for row in inputs for _,m,_,_ in row))
    total,opposite = Span(),Span()
    for i,row in enumerate(inputs):
        v,h = defaultdict(F),defaultdict(F)
        for c,m,a,s in row:
            for b,t in unit_lift(m,a,s,M).items():
                u = F(c)*t
                v[s,b] += u
                h[s,min(b,M-b)] += u if b<M-b else -(-1)**s*u
        total.add({k:c for k,c in v.items() if c},i)
        opposite.add({k:c for k,c in h.items() if c},i)
    upper = len(total.rows)
    return upper-len(opposite.rows),upper

