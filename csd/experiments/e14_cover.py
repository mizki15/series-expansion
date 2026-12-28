from csd.space import *
from csd.space_verify import reference
from pathlib import Path
import csv,json
from time import perf_counter
from statistics import median

ROOT = Path(__file__).resolve().parents[1]/"results"
CASES = [
    ("A_old","atan",["1","1/2","1/3","1/5","2","5"],256,2,[5,8,239]),
    ("L_old","log",["2","3","5","7","10"],10000,1,[5,17,161,15]),
    ("A_pair","atan",["1/6","1/8"],256,2,[]),
    ("A_rat","atan",["2/7","3/8"],256,2,[]),
    ("A_signed","atan",["-2","1/3","-1/2","0"],256,2,[]),
    ("L_pair","log",["3/2","7/5"],256,2,[]),
    ("L_rat","log",["2/3","3/7","7/11"],256,2,[]),
    ("L_small","log",["2","3"],10000,1,[]),
    ("L_dep","log",["2","3","5","6","10","15","30"],10000,1,[]),
    ("L_wide","log",["2","3","5","7","11","13","17","19","23","29"],256,2,[])]


def run():
    data,rows,cache = [],[],{}
    for name,k,ts,b,max_e,old in CASES:
        if (k,b) not in cache:
            start = perf_counter()
            cache[k,b] = dictionary(k,b),1000*(perf_counter()-start)
        atoms,build = cache[k,b]
        vals = list(map(F,ts))
        ranker = Span()
        for i,t in enumerate(vals):
            ranker.add(vector(k,t),i)
        r = len(ranker.rows)
        for e in range(max_e+1):
            start = perf_counter()
            plan = solve(k,vals,atoms,extra=e)
            elapsed = 1000*(perf_counter()-start)
            lower = (r+e+1)*terms(b,104)
            if not plan:
                rows.append([name,k,b,r,e,"infeasible","","",lower,"",round(build,2),round(elapsed,2),"",""])
                continue
            times = []
            for _ in range(5):
                start = perf_counter()
                pairs = intervals(plan)
                times.append(1000*(perf_counter()-start))
            for t,(l,h) in zip(vals,pairs):
                a,z = reference(k,t)
                assert max(a,l)<=min(z,h) and h-l<=F(2,10**100)
            data.append(dict(case=name,targets=ts,bound=b,extra=e,**plan))
            rows.append([name,k,b,r,e,plan["cost"]," ".join(map(str,sorted(plan["atoms"]))),
                        plan["tested"],lower,plan["cost"]<=lower,round(build,2),round(elapsed,2),
                        round(median(times),3),sum(terms(m,104) for m in old) if old else ""])
        print(name,rows[-1],flush=True)
    with (ROOT/"e14_cover.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow("case kind bound rank extra cost atoms spaces next_lower global_in_dictionary build_ms solve_ms eval_ms old_same_guard".split())
        w.writerows(rows)
    (ROOT/"e14_plans.json").write_text(json.dumps(data,default=str,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
