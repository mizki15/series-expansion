"""Paired Euler recurrences for rational angles and split-prime logs."""
from fractions import Fraction as F
from .space import vector, Span, split, factors


def params(k):
    k = F(k)
    if k<=0:
        raise ValueError("positive k required")
    k = max(k,2/k)
    m,n = k/2-1/k,k/2+1/k
    return m,n,1/(1+m*m)


def outputs(k):
    m,n,q = params(k)
    return 1/m,(n+1)/(n-1)


def prefix(pmax):
    return [p for p in range(5,pmax+1,4) if list(factors(p))==[p]]


def triangular(ps):
    """For an initial segment of at least two split primes."""
    if not ps or ps!=prefix(ps[-1]) or len(ps)<2:
        raise ValueError("expected a split-prime prefix through at least 13")
    ks = [F(2),F(4),F(6)]
    for p in ps[2:]:
        a,b = split(p)
        k = F(a-b,b)
        ks.append(max(k,2/k))
    return ks


def plan(ps,ks):
    angles,logs = Span(),Span()
    for k in ks:
        t,z = outputs(k)
        av,lv = vector("atan",t),vector("log",z)
        if not set(av)<=set(ps)|{2} or not set(lv)<=set(ps):
            raise ValueError("outside prefix")
        angles.add(av,k)
        logs.add(lv,k)
    if len(angles.rows)!=len(ps)+1 or len(logs.rows)!=len(ps):
        raise ValueError("incomplete span")
    return angles,logs


def select(ps,height):
    """Cheapest angle basis in a finite box. Check that logs come along."""
    candidates = sorted({F(a,b) for a in range(2,height+1)
                         for b in range(1,a) if a*a>2*b*b},reverse=True)
    basis = Span()
    chosen = []
    for k in candidates:
        a,b = k.as_integer_ratio()
        x,y = (a+b)**2+b*b,(a-b)**2+b*b
        for p in ps:
            while x%p==0:
                x //= p
            while y%p==0:
                y //= p
        if x not in (1,2) or y not in (1,2):
            continue
        v = vector("atan",outputs(k)[0])
        if basis.add(v,k):
            chosen.append(k)
        if len(chosen)==len(ps)+1:
            plan(ps,chosen)
            return chosen
    raise ValueError("box too small")


def count(k,d):
    """One conservative truncation criterion for both outputs."""
    m,n,q = params(k)
    goal = F(1,10**d)
    def sufficient(i):
        return 2*n*q*q**i <= (1-q)*goal
    lo,hi = -1,1
    while not sufficient(hi):
        hi *= 2
    while hi-lo>1:
        i = (lo+hi)//2
        if sufficient(i):
            hi = i
        else:
            lo = i
    return hi


def pair(k,d):
    m,n,q = params(k)
    N = count(k,d)
    term = F(1)
    sums = [F(0),F(0)]
    for i in range(N):
        sums[i%2] += term
        term *= q*F(2*i+2,2*i+3)
    even,odd = sums
    return ((m*q*(even+odd),m*q*term/(1-q)),
            (2*n*q*(even-odd),2*n*q*term))


def evaluate(ps,ks,digits):
    angles,logs = plan(ps,ks)
    targets = []
    for kind,space,keys in [("atan",angles,[2]+ps),("log",logs,ps)]:
        for p in keys:
            rem,coeff = space.reduce({p:1})
            assert not rem
            targets.append((kind,p,coeff))
    d = digits
    amp = max(sum(map(abs,c.values())) for _,_,c in targets)
    while 10**(d-digits)<amp:
        d += 1
    vals = {k:pair(k,d) for k in ks}
    for kind,p,coeff in targets:
        i = int(kind=="log")
        mid = sum(c*vals[k][i][0] for k,c in coeff.items())
        rad = sum(abs(c)*vals[k][i][1] for k,c in coeff.items())
        assert rad<=F(1,10**digits)
        yield kind,p,mid-rad,mid+rad,d
