"""Exhaust all 105 pairs from a fixed consecutive denominator range."""
import csv
from itertools import combinations
from pathlib import Path
from fractions import Fraction as F
from csd.space import dictionary,solve,intervals,terms
from csd.space_verify import reference

if __name__=="__main__":
    atoms = dictionary("atan",256)
    path = Path(__file__).resolve().parents[1]/"results"/"e15_pairs.csv"
    with path.open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow("a b rank cost0 cost1 cost2 best_atoms lower global_in_dictionary".split())
        for a,b in combinations(range(2,17),2):
            ts = [F(1,a),F(1,b)]
            plans = [solve("atan",ts,atoms,extra=e) for e in range(3)]
            p = plans[-1]
            for t,(l,h) in zip(ts,intervals(p)):
                x,y = reference("atan",t)
                assert max(x,l)<=min(y,h)
            lower = (p["rank"]+3)*terms(256,104)
            w.writerow([a,b,p["rank"],*[q["cost"] if q else "" for q in plans],
                        " ".join(map(str,sorted(p["atoms"]))),lower,p["cost"]<=lower])
