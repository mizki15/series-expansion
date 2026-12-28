"""Measure selection overhead on the pre-existing normalized corpus."""
import csv
import json
from fractions import Fraction as F
from statistics import median
from time import perf_counter as clock
from csd.evaluate import make_candidate
from csd.transform import discover
from e08_sparse import ROOT


def measure(path):
    d = json.loads(path.read_text(encoding="utf8"))
    i,e = d["integral"],d["enclosure"]
    c = make_candidate(i["kappa"],i["alpha"],i["log_power"],i["A"],i["B"],d["P"])
    times = []
    for _ in range(51):
        start = clock()
        o = discover(c)
        times.append(1000*(clock()-start))
    v = o.run(F(e["eps"]))
    assert all(v[key]==F(e[key]) for key in ("N","lo","hi","value"))
    return [path.stem,o.name,round(median(times[1:]),5),round(v["eval_s"]*1000,4)]


if __name__ == "__main__":
    with (ROOT/"e11_archive.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case","plan","search_ms","single_eval_ms"])
        for p in sorted((ROOT/"certificates").glob("*.json")):
            row = measure(p)
            print(row)
            writer.writerow(row)
