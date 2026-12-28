"""Hold evaluator fixed to isolate marginal gains of joint selection."""
import csv
from statistics import median
from time import perf_counter
from e12_shared import GROUPS,ROOT
from csd.shared import candidates,expand,complements,terms,optimize,evaluate_plan


def benchmark(sign,targets,digits):
    seed = candidates(sign,targets,16)
    rows = complements(sign,targets,expand(seed),seed)
    solo = dict(formulas=[min(row,key=lambda f:(sum(terms(m,digits) for m,_ in f),f)) for row in rows])
    joint = optimize(rows,digits)
    times = [[],[]]
    for j in range(8):
        outputs = [None,None]
        for i in (j%2,1-j%2):
            terms.cache_clear()
            start = perf_counter()
            outputs[i] = evaluate_plan(sign,(solo,joint)[i],digits)
            if j:
                times[i].append((perf_counter()-start)*1000)
        assert all(max(a,c)<=min(b,d) for (a,b),(c,d) in zip(*outputs))
    a,b = map(median,times)
    return [sign,digits-1,joint["cached"],joint["terms"],round(a,4),round(b,4),round(a/b,3)]


if __name__=="__main__":
    with (ROOT/"e13_ablation.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow("sign digits cached_N joint_N cached_ms joint_ms ratio".split())
        for sign,_,targets,_ in GROUPS:
            for d in (101,501,1001):
                row = benchmark(sign,targets,d)
                print(row)
                w.writerow(row)
