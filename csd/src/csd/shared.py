"""Joint discovery of short identities for atan (+1) or atanh (-1)."""
from fractions import Fraction as F
from functools import lru_cache
from math import gcd

LIMIT = 12


def atoms(sign, bound=128):
    # (a,b) represents tan or tanh of n times the atom at 1/m.
    for m in range(2, bound+1):
        a,b = 0,1
        for n in range(1,LIMIT+1):
            a,b = m*a+b,m*b-sign*a
            if b <= 0:
                break
            yield F(a,b),m,n


def candidates(sign, targets, bound=128):
    if sign not in (1,-1):
        raise ValueError("expected +1 or -1")
    table = dict(atoms_index(sign,bound))
    rows = []
    for t in targets:
        x,y = F(t).as_integer_ratio()
        if x <= 0 or (sign == -1 and x>=y):
            raise ValueError("expected positive argument in principal domain")
        row = set()
        for (a,b),(m,n) in table.items():
            u,v = x*b-y*a, y*b+sign*x*a
            if not u:
                row.add(((m,n),))
                continue
            # Cheap rejection before reducing the residual.
            if abs(u)*2 <= v and v%abs(u)==0 and v//abs(u)>bound:
                other = (v//abs(u),1)
            else:
                g = gcd(u,v)
                other = table.get((abs(u)//g,v//g))
            if other and other[0]!=m:
                k,j = other
                row.add(tuple(sorted(((m,n),(k,j if u>0 else -j)))))
        if not row:
            raise ValueError(f"no identity for {t} in this dictionary")
        rows.append(sorted(row))
    return rows


def atoms_index(sign,bound):
    for t,m,n in atoms(sign,bound):
        yield t.as_integer_ratio(),(m,n)


@lru_cache(maxsize=4096)
def terms(m,digits):
    # Tail <= 1/((2N+1) m^(2N-1) (m^2-1)).
    goal = 4*LIMIT*10**digits
    if m*m-1 >= goal*m:
        return 0
    def enough(n):
        return (2*n+1)*m**(2*n-1)*(m*m-1) >= goal
    lo,hi = 0,1
    while not enough(hi):
        hi *= 2
    while hi-lo>1:
        mid = (lo+hi)//2
        if enough(mid):
            hi = mid
        else:
            lo = mid
    return hi


def optimize(rows,digits):
    """Exact branch and bound for the weighted union of atom sets."""
    if digits < 1 or not rows or not all(rows):
        raise ValueError("nonempty rows and positive digits required")
    costs = {m:terms(m,digits) for row in rows for f in row for m,_ in f}
    def cost(ms):
        return sum(costs[m] for m in ms)
    def keys(f):
        return frozenset(m for m,_ in f)
    def rank(f):
        return cost(keys(f)), f
    separate = [min(row,key=rank) for row in rows]
    union = frozenset().union(*map(keys,separate))
    best = cost(union)
    solution = separate[:]
    seen = set()
    choices = [[(keys(f),f) for f in row] for row in rows]

    def visit(used,total):
        nonlocal best,solution
        if total>=best or used in seen:
            return
        seen.add(used)
        left = []
        for row in choices:
            if any(s<=used for s,_ in row):
                continue
            adds = {s-used for s,_ in row}
            viable = [(cost(a),tuple(sorted(a))) for a in adds if total+cost(a)<best]
            if not viable:
                return
            left.append(sorted(viable))
        if not left:
            best = total
            solution = [min((f for s,f in row if s<=used),key=rank) for row in choices]
            return
        for extra,a in min(left,key=lambda v:(len(v),-v[0][0])):
            visit(used.union(a),total+extra)
    visit(frozenset(),0)
    return dict(formulas=solution,terms=best,independent=sum(rank(f)[0] for f in separate),
                cached=cost(union),visited=len(seen))


def evaluate_plan(sign, plan, digits):
    # Integer fixed-point accumulation. Floor error < 1 unit per term.
    fs = plan["formulas"]
    if sign not in (-1,1) or digits<1 or not fs:
        raise ValueError("invalid sign, precision or plan")
    for f in fs:
        if (not f or sum(abs(c) for _,c in f)>2*LIMIT or
                any(type(m)!=int or m<2 or type(c)!=int for m,c in f)):
            raise ValueError("invalid atom or coefficient budget exceeded")
    counts = {m:terms(m,digits) for f in fs for m,_ in f}
    scale = 10**digits * 8*LIMIT*max(1,max(counts.values()))
    values = {}
    for m,n in counts.items():
        s,p = 0,m
        for j in range(n):
            s += ((-sign)**(j%2)*scale)//((2*j+1)*p)
            p *= m*m
        tail = F(m*m,(2*n+1)*p*(m*m-1))
        values[m] = (F(s,scale)-tail,F(s+n,scale)+tail)
    out = []
    for f in fs:
        lo = hi = F(0)
        for m,c in f:
            a,b = values[m]
            lo += min(c*a,c*b)
            hi += max(c*a,c*b)
        out.append((lo,hi))
    return out

def expand(rows, rounds=2):
    """Eliminate a shared term using two identities for the same target."""
    from itertools import combinations
    def combine(f,g,factor):
        d = dict(f)
        for m,c in g:
            d[m] = d.get(m,0)+factor*c
        return tuple(sorted((m,c) for m,c in d.items() if c))
    relations = {combine(f,g,-1) for row in rows for f,g in combinations(row,2)}
    for _ in range(rounds):
        result = []
        for row in rows:
            new = set(row)
            for f in row:
                for rel in relations:
                    for m,c in rel:
                        a = dict(f).get(m,0)
                        if a and a%c==0:
                            h = combine(f,rel,-a//c)
                            if h and len(h)<=4 and sum(abs(j) for _,j in h)<=2*LIMIT:
                                new.add(h)
            # A superset can never lower union cost. Keep all during expansion.
            result.append(sorted(new))
        rows=result
    return rows

def complements(sign,targets,rows,seed):
    """atan(t)+atan(1/t)=2 atan(1). Reuse an available representation."""
    if sign != 1 or 1 not in targets:
        return rows
    out = []
    for t,row in zip(targets,rows):
        new = set(row)
        if t>1 and F(1,t) in targets:
            for beta in seed[targets.index(F(1,t))]:
                for q in seed[targets.index(1)]:
                    d = {m:2*c for m,c in q}
                    for m,c in beta:
                        d[m] = d.get(m,0)-c
                    f = tuple(sorted((m,c) for m,c in d.items() if c))
                    if sum(abs(c) for m,c in f)<=2*LIMIT:
                        new.add(f)
        out.append(sorted(new))
    return out

def search(sign,targets,digits,rounds=2,bound=16):
    base = candidates(sign,targets,bound)
    return optimize(complements(sign,targets,expand(base,rounds),base),digits)
