"""Run with PYTHONPATH=src from csd. Exact equality is required before timing is reported."""
import csv
import json
from fractions import Fraction as F
from pathlib import Path
from statistics import median
from csd.evaluate import evaluate, make_candidate

ROOT = Path(__file__).resolve().parents[1] / "results"
P = [F(98,99), F(-80,99), F(32,99)]
EPS = F(1, 10**100)


def lift(p, g):
    out = [0] * (g * (len(p)-1) + 1)
    out[::g] = p
    return out


def run(name, g, kappa, k, A):
    c = make_candidate(kappa, 1, k, A, lift([1,1],g), lift(P,g))
    times = {False: [], True: []}
    results = {}
    for i in range(8):
        for sparse in (i % 2 == 0, i % 2 != 0):
            v = evaluate(c, EPS, sparse=sparse)
            results[sparse] = v
            if i:
                times[sparse].append(v["eval_s"] * 1000)
    d, s = results[False], results[True]
    assert all(d[key] == s[key] for key in ("N","method","lo","hi","value"))
    assert 0 <= s["hi"]-s["lo"] <= 2*EPS
    if name in ("pi", "catalan"):
        old = json.loads((ROOT/"certificates"/(name+".json")).read_text())["enclosure"]
        assert all(F(old[key]) == s[key] for key in ("lo","hi","N"))
    a,b = map(median, (times[False],times[True]))
    return [name,g,k,s["N"],s["method"],d["state_dim"],s["state_dim"],
            round(a,3),round(b,3),round(a/b,2),format(float(s["hi"]-s["lo"]),".4g")]


if __name__ == "__main__":
    rows = [["case","g","k","N","method","dense_dim","sparse_dim","dense_ms",
             "sparse_ms","speedup","width"]]
    for args in [("normalized_log2",1,1,0,[1]), ("pi",2,4,0,[1]), ("catalan",2,1,1,[1]),
                 ("one",4,1,2,[1]), ("two",4,1,2,[1,1]), ("four",4,1,2,[1]*4)]:
        rows.append(run(*args))
        print(rows[-1], flush=True)
    with (ROOT/"e08_sparse.csv").open("w",newline="") as f:
        csv.writer(f).writerows(rows)
