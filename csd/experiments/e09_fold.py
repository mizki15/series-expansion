"""Compare raw, folded and folded + sparse evaluation of one integral."""
import csv
from fractions import Fraction as F
from pathlib import Path
from statistics import median
from csd.evaluate import make_candidate, evaluate
from csd.fold import fold_symmetric
from csd.polynomial import ppow, pcompose
from e08_sparse import P, EPS, ROOT


def run(g, alpha, A):
    z = ppow([-1,2],g)
    c = make_candidate(1,alpha,0,A,pcompose([1,1],z),pcompose(P,z))
    f = fold_symmetric(c)
    opts = [(c,False),(f,False),(f,True)]
    times = [[],[],[]]
    ref = None
    dims = [0]*3
    for t in range(7):
        for j in range(3):
            i = (j+t)%3
            cand, sparse = opts[i]
            v = evaluate(cand,EPS,sparse=sparse)
            signature = tuple(v[key] for key in ("N","lo","hi","method"))
            if ref is None:
                ref = signature
            assert signature == ref
            dims[i] = v["state_dim"]
            if t:
                times[i].append(v["eval_s"]*1000)
    ms = [median(x) for x in times]
    return [g,alpha,str(A),ref[0],*dims,*[round(m,3) for m in ms],round(ms[0]/ms[2],2)]


if __name__ == "__main__":
    rows = [["g","alpha","A","N","raw_dim","fold_dim","both_dim","raw_ms","fold_ms","both_ms","raw_over_both"]]
    for args in [(2,1,[1]),(4,1,[1]),(4,1,[1,1]),(4,3,[1,1])]:
        rows.append(run(*args))
        print(rows[-1])
    with (ROOT/"e09_fold.csv").open("w",newline="") as f:
        csv.writer(f).writerows(rows)
