"""Search and verify common series, compare against archived CSD candidates."""
import csv
import json
from fractions import Fraction as F
from pathlib import Path
from statistics import median
from time import perf_counter
from csd.evaluate import evaluate, make_candidate
from csd.shared import search, evaluate_plan, terms, candidates, optimize
from csd.shared_verify import verify

ROOT = Path(__file__).resolve().parents[1]/"results"
GROUPS = [
    (1, ["arctan_1_2","arctan_1_3","arctan_1_5","arctan_2","arctan_5","pi"],
     [F(1,2),F(1,3),F(1,5),F(2),F(5),F(1)],[1,1,1,1,1,4]),
    (-1,["log_"+str(i) for i in (2,3,5,7,10)],[F(i-1,i+1) for i in (2,3,5,7,10)],[2]*5)]


def run(sign,names,targets,factors):
    certs = [json.loads((ROOT/"certificates"/(name+".json")).read_text()) for name in names]
    cs = []
    for d in certs:
        i = d["integral"]
        cs.append(make_candidate(i["kappa"],i["alpha"],i["log_power"],i["A"],i["B"],d["P"]))
    times = [[],[],[]]
    eps = F(1,10**100)
    for rep in range(6):
        for j in range(3):
            which = (rep+j)%3
            terms.cache_clear()
            start = perf_counter()
            if which==0:
                raw = [evaluate(c,eps) for c in cs]
            else:
                if which==1 or rep==0 and which==2:
                    plan = search(sign,targets,101)
                values = evaluate_plan(sign,plan,101)
                intervals = [(k*l,k*h) for (l,h),k in zip(values,factors)]
            if rep:
                times[which].append(1000*(perf_counter()-start))
    records = []
    for name,t,f,k,(lo,hi),v,d in zip(names,targets,plan["formulas"],factors,intervals,raw,certs):
        assert verify(sign,t,f,lo/k,hi/k,101)
        assert v["lo"]==F(d["enclosure"]["lo"]) and v["hi"]==F(d["enclosure"]["hi"])
        assert max(lo,v["lo"])<=min(hi,v["hi"]) and hi-lo<=2*eps
        records.append(dict(name=name,sign=sign,t=str(t),factor=k,formula=f,lo=str(lo),hi=str(hi)))
    a,b,c = map(median,times)
    seed = optimize(candidates(sign,targets,16),101)
    return [sign,sum(v["N"] for v in raw),seed["terms"],plan["independent"],plan["cached"],plan["terms"],
            *[round(x,4) for x in (a,b,c,a/b)]], records


if __name__=="__main__":
    rows,records = [],[]
    for group in GROUPS:
        row,cert = run(*group)
        print(row,flush=True)
        rows.append(row)
        records.extend(cert)
    with (ROOT/"e12_shared.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow("sign raw_N seed_N independent_N cached_N joint_N raw_ms search_and_eval_ms eval_ms speedup".split())
        w.writerows(rows)
    (ROOT/"e12_shared.json").write_text(json.dumps(records,indent=2)+"\n",encoding="utf8")
