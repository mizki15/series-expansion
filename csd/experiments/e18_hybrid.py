"""Lagrangian lower bound and feasible hybrid of paired and solo Euler sums."""
from math import isqrt
from fractions import Fraction as F
from csd.paired import Span, vector, split, prefix
from csd.space_verify import reference
from e17_paired import single_dictionary
from pathlib import Path
import csv


def options(ps,pool,angle,d):
    out = {}
    keep = set(ps)|({2} if angle else set())
    for m in pool:
        v = vector("atan",1/m) if angle else vector("log",(m+1)/(m-1))
        if not set(v)<=keep:
            continue
        q = 1/(m*m+(1 if angle else -1))
        factor = m*q/(1-q) if angle else 2*m*q
        # If even 2048 terms are insufficient the atom cannot improve
        # our feasible solutions below that threshold.
        goal = F(1,10**d)
        low,i = -1,1
        while i<=2048 and factor*q**i>goal:
            low,i = i,2*i
        if i>2048:
            continue
        while i-low>1:
            mid = (i+low)//2
            if factor*q**mid<=goal:
                i = mid
            else:
                low = mid
        out[m] = (v,i)
    return out


def greedy(opts,prices):
    sp = Span()
    selected = set()
    for m in sorted(opts,key=lambda m:(prices[m],-m)):
        if sp.add(opts[m][0],m):
            selected.add(m)
    return selected


def optimize(ps,pools,d=105):
    a,l = [options(ps,pool,i==0,d) for i,pool in enumerate(pools)]
    edges = []
    for m in a:
        t = m*m+2
        n = F(isqrt(t.numerator),isqrt(t.denominator))
        if n*n==t and n in l:
            edges.append((m,n))
    ca,cl = [{m:c for m,(_,c) in opt.items()} for opt in (a,l)]
    sa,sl = greedy(a,ca),greedy(l,cl)
    base = sum(ca[m] for m in sa)+sum(cl[n] for n in sl)
    # Split the discount between endpoints. Each side is a weighted linear matroid.
    discount = {(m,n):min(ca[m],cl[n]) for m,n in edges}
    x = {e:discount[e]//2 for e in edges}
    shared0 = [(m,n) for m,n in edges if m in sa and n in sl]
    lower,upper = 0,base-sum(discount[e] for e in shared0)
    solution = sa,sl,shared0
    # With only linked prices moving down, an unlinked column already
    # dependent on its predecessors can never be required by the greedy scan.
    short_a = {m:a[m] for m in sa|{m for m,n in edges}}
    short_l = {n:l[n] for n in sl|{n for m,n in edges}}
    seen = set()
    for step in range(151):
        pa,pl = ca.copy(),cl.copy()
        for (m,n),v in x.items():
            pa[m] -= v
            pl[n] -= discount[m,n]-v
        sa,sl = greedy(short_a,pa),greedy(short_l,pl)
        lb = sum(pa[m] for m in sa)+sum(pl[n] for n in sl)
        if lb>lower:
            lower = lb
            prices = x.copy()
        shared = [(m,n) for m,n in edges if m in sa and n in sl]
        cost = sum(ca[m] for m in sa)+sum(cl[n] for n in sl)-sum(discount[e] for e in shared)
        if cost<upper:
            upper,solution = cost,(sa,sl,shared)
        key = (frozenset(sa),frozenset(sl))
        if key not in seen and lower<upper:
            seen.add(key)
            for side in (0,1):
                a0,l0 = sa,sl
                if side:
                    adj = {m:ca[m]-discount[m,n] for m,n in edges if n in sl}
                    a0 = greedy(short_a,ca|adj)
                else:
                    adj = {n:cl[n]-discount[m,n] for m,n in edges if m in sa}
                    l0 = greedy(short_l,cl|adj)
                both = [(m,n) for m,n in edges if m in a0 and n in l0]
                val = sum(ca[m] for m in a0)+sum(cl[n] for n in l0)-sum(discount[e] for e in both)
                if val<upper:
                    upper,solution = val,(a0,l0,both)
        if lower==upper:
            break
        for (m,n),v in x.items():
            delta = int(n in sl)-int(m in sa)
            x[m,n] = min(discount[m,n],max(0,v+delta*max(1,20//(1+step))))
    assert lower<=upper<2048
    # Replay certificate on the full dictionaries without greedy pruning.
    pa,pl = ca.copy(),cl.copy()
    for (m,n),v in prices.items():
        assert 0<=v<=discount[m,n]
        pa[m] -= v
        pl[n] -= discount[m,n]-v
    assert sum(pa[m] for m in greedy(a,pa))+sum(pl[n] for n in greedy(l,pl))==lower
    return base,lower,upper,solution,(a,l),prices


def check(ps,solution,opts):
    sa,sl,shared = solution
    by_q = {}
    for i,S in enumerate((sa,sl)):
        for m in S:
            q = 1/(m*m+(1 if i==0 else -1))
            by_q[q] = max(by_q.get(q,0),opts[i][m][1])
    raw = {}
    for q,N in by_q.items():
        t = F(1)
        sums = [F(0),F(0)]
        for j in range(N):
            sums[j%2] += t
            t *= q*F(2*j+2,2*j+3)
        raw[q] = (sums[0]+sums[1],sums[0]-sums[1],t)
    for i,S in enumerate((sa,sl)):
        sp = Span()
        values = {}
        for m in sorted(S,reverse=True):
            sp.add(opts[i][m][0],m)
            q = 1/(m*m+(1 if i==0 else -1))
            values[m] = ((1+i)*m*q*raw[q][i],(1+i)*m*q*raw[q][2]/(1 if i else 1-q))
        for p in (ps if i else [2]+ps):
            rest,f = sp.reduce({p:1})
            assert not rest
            mid = sum(c*values[m][0] for m,c in f.items())
            radius = sum(abs(c)*values[m][1] for m,c in f.items())
            if i:
                x,y = reference("log",p)
            else:
                u,v = split(p) if p!=2 else (1,1)
                x,y = reference("atan",F(v,u))
            assert radius<=F(1,10**100) and max(x,mid-radius)<=min(y,mid+radius)
    return sum(by_q.values())


if __name__=="__main__":
    pools = single_dictionary(128)
    rows = []
    certs = {}
    for p in (13,17,29,37,41,53,61,73,89,97):
        ps = prefix(p)
        base,lo,hi,sol,opts,prices = optimize(ps,pools)
        certs[p] = [[str(m),str(n),v] for (m,n),v in sorted(prices.items())]
        assert check(ps,sol,opts)==hi
        a,l,edges = sol
        row = [p,len(ps),base,lo,hi,len(edges),len(a)+len(l)-len(edges),
               " ".join(map(str,sorted(a)))," ".join(map(str,sorted(l)))]
        rows.append(row)
        print(row[:7],flush=True)
    import json
    (Path(__file__).resolve().parents[1]/"results"/"e18_prices.json").write_text(json.dumps(certs,indent=1)+"\n",encoding="utf8")
    with (Path(__file__).resolve().parents[1]/"results"/"e18_hybrid.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("max_prime n solo lower hybrid shared streams angle_m log_n".split())
        w.writerows(rows)

