"""End-to-end comparison against all generated plans, including no change."""
import csv
import random
from math import prod
from statistics import median
from time import perf_counter as clock
from fractions import Fraction as F
from csd.transform import plans, discover
from csd.evaluate import make_candidate
from csd.polynomial import ppow, pmul, pcompose, pderiv
from e08_sparse import ROOT, P


def cases():
    for name,h,a,k in [
        ("log2",[0,1],[1],0),("plain",[0,F(1,2),F(1,2)],[1],0),
        ("pi_over4",[0,0,1],[1],0),("catalan",[0,0,1],[1],1),
        ("blocks",ppow([0,1],4),[1,1],2),
        ("fold",ppow([-1,2],2),[1,1],0),
        ("fold4",ppow([-1,2],4),[1,1],0),
        ("fold_mix",ppow([-1,2],4),[0,0,1,1],0),
        ("right",ppow([1,-1],3),[1,1],0),
        ("right4",ppow([1,-1],4),[1],0)]:
        yield name,make_candidate(1,1,k,a,pcompose([1,1],h),pcompose(P,h))
    for name,h in [("quadratic",[0,F(1,2),F(1,2)]),("smooth",[0,0,3,-2]),
                   ("quartic",[0,F(1,4),F(1,4),0,F(1,2)]),
                   ("nested",ppow([0,F(1,2),F(1,2)],2))]:
        a = pmul(pderiv(h),pcompose([1,1],h))
        yield name,make_candidate(1,1,0,a,pcompose([1,1],h),pcompose(P,h))


def bench(name,c,digits,rng):
    opts = list(plans(c))
    eps = F(1,10**digits)
    ref = None
    timings = {o.name:[] for o in opts}
    timings["auto"] = []
    searches = []
    for rep in range(6):
        order = opts+[None]
        rng.shuffle(order)
        for option in order:
            start = clock()
            o = option or discover(c)
            split = clock()
            v = o.run(eps)
            end = clock()
            sig = tuple(v[x] for x in ("lo","hi","N","method","value"))
            if ref is None:
                ref = sig
            assert ref == sig and 0 <= v["hi"]-v["lo"] <= 2*eps
            if rep:
                timings[option.name if option else "auto"].append(1000*(end-start))
                if option is None:
                    searches.append(1000*(split-start))
    ms = {k:median(t) for k,t in timings.items()}
    winner = discover(c)
    best = min(opts,key=lambda o:ms[o.name])
    for o in opts:
        detail.writerow([name,digits,o.name,o.dim,o.score,round(ms[o.name],4)])
    return [name,digits,ref[2],len(opts),winner.name,best.name,c.state_dim,winner.dim,
            *[round(x,4) for x in (ms["raw"],median(searches),ms["auto"],ms[winner.name],
                                    ms[best.name],ms["raw"]/ms["auto"],ms[winner.name]/ms[best.name])]]


if __name__ == "__main__":
    rng = random.Random(20261228)
    with (ROOT/"e10_plans.csv").open("w",newline="") as f, (ROOT/"e10_auto.csv").open("w",newline="") as out:
        detail = csv.writer(f)
        detail.writerow("case digits plan dim score ms".split())
        w = csv.writer(out)
        w.writerow("case digits N count selected fastest before after raw_ms search_ms auto_ms selected_ms best_ms speedup ratio".split())
        for name,c in cases():
            for digits in (30,100):
                row = bench(name,c,digits,rng)
                w.writerow(row)
                print(row,flush=True)
