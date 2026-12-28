"""Exact linear coordinates of polynomially weighted hypergeometric E-values.

Parameters and scale are rational. Include the factorial's 1 in beta.
See results/research_e19_e20.md for hypotheses and proof.
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import accumulate
from math import lcm,prod
from .polynomial import ptrim,pmul,pcompose,peval,pscale,psub,padd
from .space import Span,axpy,clean


@dataclass(frozen=True)
class Series:
    alpha: tuple
    beta: tuple
    scale: F = F(1)
    weight: tuple = (1,)

    def __post_init__(self):
        for key in ("alpha","beta","weight"):
            object.__setattr__(self,key,tuple(map(F,getattr(self,key))))
        object.__setattr__(self,"scale",F(self.scale))
        if (not self.scale or self.gap<=0 or
                any(x<=0 for x in self.alpha+self.beta)):
            raise ValueError("positive parameters, nonzero scale and positive gap required")

    @property
    def gap(self):
        return len(self.beta)-len(self.alpha)

    def ratio(self,n):
        return self.scale*prod(n+x for x in self.alpha)/prod(n+x for x in self.beta)


def sections(s,D):
    """Exact residue-class splitting, with gap D and polynomial prefactor."""
    h = D//s.gap
    first = F(1)
    for r in range(h):
        def params(xs):
            return tuple((x+r+j)/h for x in xs for j in range(h))
        yield Series(params(s.alpha),params(s.beta),s.scale**h/h**D,
                     pscale(pcompose(s.weight,[r,h]),first))
        first *= s.ratio(r)


def signature(s):
    counts = defaultdict(int)
    for xs,sign in [(s.alpha,1),(s.beta,-1)]:
        for x in xs:
            counts[(x-1)%1+1] += sign
    return s.scale,tuple(sorted(clean(counts).items()))


def core(group):
    """Unimodal lower minorant of signed suffix profiles in each residue."""
    aa,bb = [],[]
    weights = [list(s.weight) for s in group]
    jumps = defaultdict(lambda:[defaultdict(int) for _ in group])
    for i,s in enumerate(group):
        for xs,sgn in [(s.alpha,1),(s.beta,-1)]:
            for x in xs:
                j = (x.numerator-1)//x.denominator
                jumps[x-j][i][j] += sgn
    for r,rows in sorted(jumps.items()):
        size = max(max(row,default=0) for row in rows)+1
        profiles = []
        for row in rows:
            f = [sum(row.values())]
            for j in range(size):
                f.append(f[-1]-row.get(j,0))
            profiles.append(f)
        E = list(map(min,zip(*profiles)))
        H = [max(x,y) for x,y in zip(accumulate(E,min),list(accumulate(E[::-1],min))[::-1])]
        for j in range(size):
            delta = H[j]-H[j+1]
            (aa if delta>0 else bb).extend([r+j]*abs(delta))
            for i,f in enumerate(profiles):
                for _ in range(f[j+1]-H[j+1]):
                    weights[i] = pmul(weights[i],[1,1/(r+j)])
    return Series(tuple(aa),tuple(bb),group[0].scale),weights


def product_poly(xs):
    out = [F(1)]
    for x in xs:
        out = pmul(out,[x,1])
    return out


def reduce_weight(s,w):
    """Sum(w*t) = constant + Sum(remainder*t). Also return telescoper f."""
    a = pscale(product_poly(s.alpha),s.scale)
    b = product_poly([x-1 for x in s.beta])
    rem,f = ptrim(w),[F(0)]
    while len(rem)>=len(b):
        mon = [0]*(len(rem)-len(b))+[-rem[-1]]
        image = psub(pmul(a,pcompose(mon,[1,1])),pmul(b,mon))
        rem = psub(rem,image)
        f = padd(f,mon)
    return -b[0]*f[0],rem,f


@dataclass
class Classification:
    gap: int
    cores: list
    coordinates: list
    relations: list

    @property
    def rank_with_one(self):
        return len(self.coordinates)+1-len(self.relations)

    @property
    def ambient_with_one(self):
        return 1+sum(len(s.beta) for s in self.cores)


def classify(inputs):
    """Column 0 represents 1. Relation label 0 means 1, labels 1..N refer to inputs."""
    inputs = list(inputs)
    D = lcm(*(s.gap for s in inputs))
    # Different h*|scale|^(1/h) cannot meet after ANY common refinement.
    # Compute one small stride per collision class, never instantiate global D.
    buckets = []
    for i,s in enumerate(inputs):
        for bucket in buckets:
            t = bucket[0][1]
            e = lcm(s.gap,t.gap)
            def code(x):
                return (abs(x.scale)*x.gap**x.gap)**(e//x.gap)
            if code(s)==code(t):
                bucket.append((i,s))
                break
        else:
            buckets.append([(i,s)])
    coords = [{} for _ in inputs]
    cores,offset = [],1
    for bucket in buckets:
        local = _classify_block([s for i,s in bucket])
        cores.extend(local.cores)
        for (i,s),row in zip(bucket,local.coordinates):
            coords[i] = {j+offset-1 if j else 0:v for j,v in row.items()}
        offset += local.ambient_with_one-1
    return assemble(D,cores,coords)


def _classify_block(inputs):
    D = lcm(*(s.gap for s in inputs))
    groups = defaultdict(list)
    for i,s in enumerate(inputs):
        for u in sections(s,D):
            groups[signature(u)].append((i,u))
    coords = [{} for _ in inputs]
    cores,offset = [],1
    for key in sorted(groups):
        ids,group = zip(*groups[key])
        s,weights = core(group)
        cores.append(s)
        for i,w in zip(ids,weights):
            c,r,_ = reduce_weight(s,w)
            row = {offset+j:x for j,x in enumerate(r) if x}
            row[0] = c
            coords[i] = axpy(coords[i],1,row)
        offset += len(s.beta)
    return assemble(D,cores,coords)


def assemble(D,cores,coords):
    sp = Span()
    sp.add({0:F(1)},0)
    rels = []
    for i,v in enumerate(coords,1):
        if not sp.add(v,i):
            _,coef = sp.reduce(v)
            rels.append(axpy({i:F(1)},-1,coef))
    return Classification(D,cores,coords,rels)


def log_angle_moment(kind,t,weight=(1,)):
    """Coordinates for polynomial weights on normalized Euler/log terms.

    atan: t>0, log: t>0, half: log((t+1)/(t-1)), t>sqrt(2).
    Each unweighted sum is the indicated angle or log, not its bare 2F1.
    """
    from .space import vector
    t = F(t)
    if t<=0:
        raise ValueError("positive rational input required")
    if kind=="atan":
        z = t*t/(1+t*t)
        scale = t/(1+t*t)
        beta = F(3,2)
        raw = vector("atan",t)
        family = "angle"
    elif kind=="half":
        if t*t<=2:
            raise ValueError("half requires t>sqrt(2)")
        z = -1/(t*t-1)
        scale = -2*t*z
        beta = F(3,2)
        raw = vector("log",(t+1)/(t-1))
        family = "log"
    elif kind=="log":
        if t==1:
            return {}
        if t<1:
            return {k:-v for k,v in log_angle_moment(kind,1/t,weight).items()}
        z = 1-1/t
        scale = z
        beta = F(2)
        raw = vector("log",t)
        family = "log"
    else:
        raise ValueError("unknown kind")
    # z(n+1) f(n+1) - (n+beta-1) f(n) has leading coefficient z-1.
    w = ptrim(weight)
    constant = F(0)
    while len(w)>1:
        mon = [0]*(len(w)-2)+[w[-1]/(z-1)]
        image = psub(pmul([z,z],pcompose(mon,[1,1])),pmul([beta-1,1],mon))
        w = psub(w,image)
        constant -= (beta-1)*mon[0]*scale
    row = {(family,p):a*w[0] for p,a in raw.items()}
    row["one"] = constant
    return clean(row)


def standard(alpha,beta,scale=1,weight=(1,)):
    """Return (finite prefix, positive-parameter tail or None) for weighted pFq."""
    a,b = tuple(map(F,alpha)),tuple(map(F,beta))+(F(1),)
    z = F(scale)
    if any(x<=0 and x.denominator==1 for x in b):
        raise ValueError("singular denominator parameter")
    if not z:
        return peval(weight,0),None
    stops = [-int(x) for x in a if x<=0 and x.denominator==1]
    if not stops and len(a)>=len(b):
        raise ValueError("nonterminating input must have p<=q")
    h = min(stops)+1 if stops else max(0,1+int((-min(a+b))//1))
    start,term = F(0),F(1)
    for n in range(h):
        start += term*peval(weight,n)
        term *= z*prod(n+x for x in a)/prod(n+x for x in b)
    if not term:
        return start,None
    return start,Series(tuple(x+h for x in a),tuple(x+h for x in b),z,
                        pscale(pcompose(weight,[h,1]),term))


def classify_standard(specs):
    """Classify standard (alpha,beta[,z[,weight]]) tuples, including finite sums."""
    prepared = [standard(*s) for s in specs]
    result = classify(s for _,s in prepared if s is not None)
    it = iter(result.coordinates)
    rows = [axpy(next(it) if s is not None else {},1,{0:c}) for c,s in prepared]
    return assemble(result.gap,result.cores,rows)



def moment_dimension(group):
    """Closed dimension modulo algebraic constants for all polynomial weights.

    One common signature. Uses signed suffix minima, no summation or reduction.
    """
    if not group or len({signature(s) for s in group})!=1:
        raise ValueError("expected one nonempty signature class")
    depths = defaultdict(int)
    for s in group:
        jumps = defaultdict(lambda:defaultdict(int))
        for xs,sign in [(s.alpha,1),(s.beta,-1)]:
            for x in xs:
                j = (x.numerator-1)//x.denominator
                jumps[x-j][j] += sign
        for r,counts in jumps.items():
            e = 0
            for j in sorted(counts,reverse=True):
                e += counts[j]
                depths[r] = max(depths[r],-e)
    return sum(depths.values())
