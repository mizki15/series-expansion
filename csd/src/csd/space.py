"""Rational log and atan batches as weighted linear space cover."""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import gcd, isqrt
from .shared import terms


def factors(n):
    if n<1:
        raise ValueError("positive integer required")
    p = 2
    while p*p<=n:
        while n%p==0:
            yield p
            n //= p
        p = 3 if p==2 else p+2
    if n>1:
        yield n


def clean(v):
    return {p:a for p,a in v.items() if a}


@lru_cache(maxsize=8192)
def split(p):
    # Tonelli's special case for -1, then Euclidean descent.
    z = 2
    while pow(z,(p-1)//2,p)!=p-1:
        z += 1
    a,b = p,pow(z,(p-1)//4,p)
    while b*b>p:
        a,b = b,a%b
    c = isqrt(p-b*b)
    assert b*b+c*c==p
    return max(b,c),min(b,c)


def vector(kind,t):
    """Coordinates in log primes or pi/4 (key 2) and Gaussian prime angles."""
    t = F(t)
    v = defaultdict(int)
    if kind=="log":
        if t<=0:
            raise ValueError("log domain")
        for n,s in [(t.numerator,1),(t.denominator,-1)]:
            for p in factors(n):
                v[p] += s
        return clean(v)
    if kind!="atan":
        raise ValueError("expected log or atan")
    x,y = t.denominator,abs(t.numerator)
    # Original angle = extracted terms + arg(x+iy). Keep remainder in [0,pi/4).
    def normalize(x,y):
        if y<0:
            x,y = x-y,x+y
            v[2] -= 1
        elif y>=x:
            x,y = x+y,y-x
            v[2] += 1
        d = gcd(x,y)
        assert x>y>=0
        return x//d,y//d
    x,y = normalize(x,y)
    for p in factors(x*x+y*y):
        if p==2:
            continue
        u,w = split(p)
        s = 1 if (y*u-x*w)%p==0 else -1
        a,b = x*u+s*y*w,y*u-s*x*w
        assert a%p==b%p==0
        v[p] += s
        x,y = normalize(a//p,b//p)
    assert y==0
    return {p:a if t>=0 else -a for p,a in v.items() if a}


def axpy(x,c,y):
    out = dict(x)
    for k,b in y.items():
        out[k] = out.get(k,0)+c*b
    return clean(out)


class Span:
    def __init__(self):
        self.rows = {}

    def reduce(self,v):
        coeff = {}
        for p,(r,h) in self.rows.items():
            if p in v:
                a = v[p]
                v,coeff = axpy(v,-a,r),axpy(coeff,a,h)
        return v,coeff

    def add(self,v,label):
        w,h = self.reduce(v)
        if not w:
            return False
        p = min(w)
        a = F(1,w[p])
        self.rows[p] = ({k:a*b for k,b in w.items()},
                        {k:a*b for k,b in axpy({label:1},-1,h).items()})
        return True


def line(w):
    a = F(1,w[min(w)])
    return tuple(sorted((p,b*a) for p,b in w.items()))


def cover(targets,atoms,cost,extra=1):
    """Exact minimum additive cost under rank <= rank(targets)+extra."""
    if extra<0 or any(cost[m]<0 for m in atoms):
        raise ValueError("nonnegative costs and extra required")
    space = Span()
    for i,t in enumerate(targets):
        space.add(t,i)
    rank = len(space.rows)
    groups = defaultdict(list)
    for m,v in atoms.items():
        w,_ = space.reduce(v)
        groups[line(w) if w else ()].append(m)
    inside = groups.pop((),[])
    best = None
    tested = 0

    def try_space(ms,k):
        nonlocal best,tested
        tested += 1
        basis = Span()
        chosen = []
        for m in sorted(ms,key=lambda m:(cost[m],-m)):
            if len(chosen)==rank+k:
                break
            if basis.add(atoms[m],m):
                chosen.append(m)
        if len(chosen)!=rank+k:
            return
        total = sum(cost[m] for m in chosen)
        if best and total>=best["cost"]:
            return
        fs = []
        for t in targets:
            w,f = basis.reduce(t)
            assert not w
            fs.append(f)
        best = dict(cost=total,rank=rank,atoms=chosen,formulas=fs)

    try_space(inside,0)
    if extra:
        for ms in groups.values():
            if len(ms)>=2:
                try_space(inside+ms,1)
    # Remove quotient coordinates appearing in only one atom: such an atom
    # must have zero coefficient in every target representation.
    if extra>=2:
        while True:
            counts = defaultdict(int)
            for w,ms in groups.items():
                for p,_ in w:
                    counts[p] += len(ms)
            keep = {w:ms for w,ms in groups.items() if all(counts[p]>1 for p,_ in w)}
            if len(keep)==len(groups):
                break
            groups = keep
        # A plane through an anchor becomes a line modulo that anchor.
        lines = list(groups)
        for i,w in enumerate(lines):
            p,a = w[0]
            buckets = defaultdict(list)
            for j,u in enumerate(lines):
                if j==i:
                    continue
                r = dict(u)
                key = line(axpy(r,-r[p]/a,dict(w))) if p in r else u
                buckets[key].append(j)
            for js in buckets.values():
                if js[0]<i:
                    continue
                if len(js)==1 and min(len(groups[w]),len(groups[lines[js[0]]]))<2:
                    continue
                ms = groups[w]+[m for j in js for m in groups[lines[j]]]
                try_space(inside+ms,2)
        for k in range(3,extra+1):
            seen = set()
            for combo in combinations(groups,k):
                q = Span()
                if not all(q.add(dict(w),i) for i,w in enumerate(combo)):
                    continue
                ids = tuple(j for j,w in enumerate(groups) if not q.reduce(dict(w))[0])
                if ids in seen:
                    continue
                seen.add(ids)
                lines = list(groups)
                ms = [m for j in ids for m in groups[lines[j]]]
                if len(ms)>k:
                    try_space(inside+ms,k)
    if best is None:
        return None
    best["tested"] = tested
    return best


def dictionary(kind,bound):
    return {m:vector(kind,F(m+1,m-1) if kind=="log" else F(1,m))
            for m in range(2,bound+1)}


def solve(kind,values,atoms,digits=100,extra=1):
    if digits<1:
        raise ValueError("positive digits required")
    plan = cover([vector(kind,t) for t in values],atoms,
                 {m:terms(m,digits+4) for m in atoms},extra)
    if plan:
        plan.update(kind=kind,digits=digits)
    return plan


def intervals(plan):
    """Exact partial sums and symmetric geometric remainders."""
    log = plan["kind"]=="log"
    d = plan["digits"]
    vals = {}
    for m in plan["atoms"]:
        n = terms(m,d+4)
        s = sum((F(1 if log or j%2==0 else -1,(2*j+1)*m**(2*j+1))
                 for j in range(n)),F(0))
        tail = F(m*m,(2*n+1)*m**(2*n+1)*(m*m-1))
        vals[m] = (2*s,2*tail) if log else (s,tail)
    out = []
    for f in plan["formulas"]:
        mid = sum((a*vals[m][0] for m,a in f.items()),F(0))
        rad = sum((abs(a)*vals[m][1] for m,a in f.items()),F(0))
        if rad>F(1,10**d):
            raise ArithmeticError("coefficient amplification exceeds guard budget")
        out.append((mid-rad,mid+rad))
    return out


def fallback(kind,t):
    """Construct a finite dictionary for any rational input in the domain."""
    t = F(t)
    if kind=="log":
        if t<=0:
            raise ValueError("log domain")
        # Extract powers of two, then telescope consecutive integers.
        a,b = t.numerator,t.denominator
        reverse = a<b
        if reverse:
            a,b = b,a
        f = {}
        while a>=2*b:
            b *= 2
            f[3] = f.get(3,0)+1
        for j in range(b,a):
            f[2*j+1] = f.get(2*j+1,0)+1
        return {m:-c if reverse else c for m,c in f.items()}
    if kind!="atan":
        raise ValueError("expected log or atan")
    v = abs(t)
    f = {}
    s = -1 if t<0 else 1
    if v>=1:
        f = {2:2*s,3:2*s}
        s,v = -s,1/v
    if v==1:
        return {2:-s,3:-s}
    while v:
        m = (v.denominator+v.numerator-1)//v.numerator
        f[m] = f.get(m,0)+s
        v = (m*v-1)/(m+v)
    return clean(f)


def complete(targets,atoms,cost,plan):
    """Remove rank cap, given an incumbent. Branch on a necessary support."""
    if any(c<=0 for c in cost.values()):
        raise ValueError("positive costs required")
    best = dict(plan)
    count = 0
    universe = set().union(*targets)
    index = defaultdict(set)
    for m,v in atoms.items():
        for p in v:
            index[p].add(m)
    floor = min(cost.values())

    def visit(chosen,remaining,total,seen,once):
        nonlocal best,count
        count += 1
        if total>=best["cost"]:
            return
        required = (universe-seen) | (once-universe)
        if required:
            if total+floor>=best["cost"]:
                return
            branch = min((index[p]&remaining for p in sorted(required)),key=len)
        else:
            basis = Span()
            for m in chosen:
                if not basis.add(atoms[m],m):
                    return
            rows = [basis.reduce(v) for v in targets]
            unresolved = set().union(*(w.keys() for w,_ in rows))
            if not unresolved:
                best.update(cost=total,atoms=list(chosen),formulas=[f for _,f in rows])
                return
            if total+floor>=best["cost"]:
                return
            p = min(unresolved,key=lambda p:(len(index[p]),p))
            branch = {m for m in remaining if p in basis.reduce(atoms[m])[0]}
        remaining = remaining.copy()
        for m in sorted(branch,key=lambda m:(cost[m],m)):
            remaining.remove(m)
            if total+cost[m]>=best["cost"]:
                break
            keys = atoms[m].keys()
            visit(chosen+[m],remaining,total+cost[m],seen|keys,(once-keys)|(keys-seen))
    visit([],set(atoms),0,set(),set())
    best["nodes"] = count
    return best
