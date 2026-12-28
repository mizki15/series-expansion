from csd.paired import *
from csd.space_verify import reference
from pathlib import Path
import csv
from time import perf_counter
from statistics import median


def single_dictionary(height):
    # Include every Euler pair output, plus unrestricted rational inputs
    # to each single recurrence of the same height.
    a,l = set(),set()
    for i in range(1,height+1):
        for j in range(1,i+1):
            m = F(i,j)
            a.add(m)
            if m*m>2:
                l.add(m)
                x,y,_ = params(m)
                a.add(x)
                l.add(y)
    return sorted(a,reverse=True),sorted(l,reverse=True)


def single(ps,pool,angle,d):
    space = Span()
    total = 0
    goal = len(ps)+int(angle)
    required = set(ps)|({2} if angle else set())
    for m in pool:
        v = vector("atan",1/m) if angle else vector("log",(m+1)/(m-1))
        if set(v)<=required and space.add(v,m):
            q = 1/(m*m+(1 if angle else -1))
            # Single-output geometric tail for angle; alternating for log.
            factor = m*q/(1-q) if angle else 2*m*q
            n = 0
            while factor>F(1,10**d):
                n += 1
                factor *= q
            total += n
        if len(space.rows)==goal:
            return total
    raise ValueError("insufficient dictionary")


def run():
    pool = single_dictionary(128)
    rows = []
    for p in [13,17,29,37,41,53,61,73,89,97]:
        ps = prefix(p)
        ks = select(ps,128)
        times = []
        for _ in range(4):
            start = perf_counter()
            values = list(evaluate(ps,ks,100))
            times.append((perf_counter()-start)*1000)
        for kind,j,lo,hi,d in values:
            if kind=="atan" and j!=2:
                a,b = split(j)
                t = F(b,a)
            else:
                t = 1 if kind=="atan" else j
            x,y = reference(kind,t)
            assert max(lo,x)<=min(hi,y) and hi-lo<=F(2,10**100)
        joint = sum(count(k,d) for k in ks)
        # Use the same raw absolute tolerance for component comparisons.
        a = single(ps,pool[0],True,d)
        l = single(ps,pool[1],False,d)
        row = [p,len(ps),len(values),len(ks),d,joint,a,l,round(joint/(a+l),4),
               round(median(times[1:]),3)," ".join(map(str,ks))]
        print(row,flush=True)
        rows.append(row)
    with (Path(__file__).resolve().parents[1]/"results"/"e17_paired.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow("max_prime n outputs streams digits_internal paired_steps angle_steps log_steps ratio eval_ms k".split())
        w.writerows(rows)


if __name__=="__main__":
    run()
