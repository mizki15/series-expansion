import csv
from pathlib import Path
from csd.space import dictionary,terms,cover,complete,intervals
from csd.space_verify import reference
from fractions import Fraction as F

root = Path(__file__).resolve().parents[1]/"results"
if __name__=="__main__":
    atoms = dictionary("atan",256)
    weights = {m:terms(m,104) for m in atoms}
    with (root/"e15_pairs.csv").open() as f,(root/"e16_exact.csv").open("w",newline="") as g:
        w = csv.writer(g)
        w.writerow("a b capped optimum atoms nodes".split())
        for row in csv.DictReader(f):
            a,b = int(row["a"]),int(row["b"])
            ts = [atoms[a],atoms[b]]
            ids = list(map(int,row["best_atoms"].split()))
            p = cover(ts,{i:atoms[i] for i in ids},weights,len(ids)-2)
            assert p["cost"]==int(row["cost2"])
            q = complete(ts,atoms,weights,p)
            for m,(l,h) in zip([a,b],intervals(dict(q,kind="atan",digits=100))):
                x,y = reference("atan",F(1,m))
                assert max(x,l)<=min(y,h)
            w.writerow([a,b,p["cost"],q["cost"]," ".join(map(str,sorted(q["atoms"]))),q["nodes"]])
            if p["cost"]!=q["cost"] or b==16:
                print(a,b,p["cost"],q["cost"],q["nodes"],flush=True)
