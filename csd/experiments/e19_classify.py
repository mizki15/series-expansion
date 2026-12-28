from pathlib import Path
import csv,json
from time import perf_counter
from csd.hyperclass import Series, classify, F, Span, log_angle_moment
from csd.paired import prefix,triangular,params

ROOT = Path(__file__).resolve().parents[1]/"results"


def family(h,j,z=1):
    return Series((1,)*j,(1,)*h+(2,)*j,z)


def run():
    h2 = F(1,2)
    examples = {
        "exp_cosh_sinh":[Series((),(1,),z) for z in (1,-1)]+
            [Series((),(1,b),F(1,4)) for b in (h2,1+h2)],
        "bessel_and_exp":[Series((),(1,1),z,w) for z in (1,-1) for w in ((1,),(0,1))]+
            [Series((),(1,),z) for z in (1,-1)],
        "vanishing":[Series((2,),(1,1),-1)],
        "orbit":[Series((a,),(b,1)) for a in (h2,h2+1,h2+2) for b in (h2,h2+1,h2+2)],
    }
    out = {}
    for name,ss in examples.items():
        c = classify(ss)
        out[name] = {"inputs":[vars(s) for s in ss],"cores":[vars(s) for s in c.cores],
                     "coordinates":c.coordinates,"relations":c.relations,"rank_with_one":c.rank_with_one}
    (ROOT/"e19_examples.json").write_text(json.dumps(out,default=str,indent=2)+"\n",encoding="utf8")
    rows = []
    for H in (1,2,4,8,12):
        for J in (2,6,12):
            series = [family(h,j) for h in range(1,H+1) for j in range(J+1)]
            start = perf_counter()
            c = classify(series)
            elapsed = perf_counter()-start
            assert c.rank_with_one==1+H*(J+1)-min(H,J)
            assert c.relations==[{0:1,1+(h-1)*(J+1):-1,1+(h-1)*(J+1)+h:1}
                                 for h in range(1,min(H,J)+1)]
            rows.append([H,J,len(series),c.gap,len(c.cores),c.rank_with_one,len(c.relations),round(1000*elapsed,2)])
    with (ROOT/"e19_rank.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("H J inputs global_lcm cores rank_with_one relations ms".split())
        w.writerows(rows)
    print(rows[-1])


def paired():
    rows = []
    for p in (13,17,29,37,41,53,61,73,89,97,197,397,997):
        ps = prefix(p)
        ks = triangular(ps)
        sp = Span()
        sp.add({"one":1},0)
        for k in ks:
            m,n,q = params(k)
            for kind,t in [("atan",1/m),("half",n)]:
                sp.add(log_angle_moment(kind,t),(kind,k))
        assert len(sp.rows)==2*len(ps)+2
        rows.append([p,len(ps),len(ks),2*len(ks),len(sp.rows)-1])
    with (ROOT/"e20_paired_rank.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("max_prime primes streams outputs rank_mod_algebraic".split())
        w.writerows(rows)
    print(rows[-1])


if __name__=="__main__":
    run()
    paired()
