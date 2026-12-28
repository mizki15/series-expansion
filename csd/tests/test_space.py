from fractions import Fraction as F
from itertools import combinations
from random import Random
from unittest import TestCase
import json
from pathlib import Path
from csd.space import complete, cover, fallback, vector, dictionary, solve, intervals, terms
from csd.space_verify import reference


def rank(vs):
    a = [[v.get(k,0) for k in range(5)] for v in vs]
    r = 0
    for j in range(5):
        pivot = next((i for i in range(r,len(a)) if a[i][j]),None)
        if pivot is None:
            continue
        a[pivot],a[r] = a[r],a[pivot]
        for i in range(r+1,len(a)):
            a[i] = [a[r][j]*x-a[i][j]*y for x,y in zip(a[i],a[r])]
        r += 1
    return r


class CoverTest(TestCase):
    def test_brute(self):
        rng = Random(928)
        for _ in range(60):
            def vec():
                return {p:rng.choice((-2,-1,1,2)) for p in rng.sample(range(5),rng.randrange(1,4))}
            vs = {m:vec() for m in range(7)}
            weights = {m:rng.randint(1,15) for m in vs}
            ts = [vec() for _ in range(rng.randrange(1,4))]
            r = rank(ts)
            best = first = None
            for n in range(r,r+4):
                for ids in combinations(vs,n):
                    if rank([vs[i] for i in ids])==rank([vs[i] for i in ids]+ts)==n:
                        value = sum(weights[i] for i in ids)
                        best = value if best is None else min(best,value)
                p = cover(ts,vs,weights,n-r)
                self.assertEqual(p and p["cost"],best)
                if p and first is None:
                    first = p
            if first:
                # Independent full scan of every subset, including rank > r+3.
                exact = min(sum(weights[i] for i in ids)
                            for n in range(r,6) for ids in combinations(vs,n)
                            if rank([vs[i] for i in ids])==rank([vs[i] for i in ids]+ts)==n)
                self.assertEqual(complete(ts,vs,weights,first)["cost"],exact)

    def test_fallback(self):
        for kind in ("atan","log"):
            for i in range(-15 if kind=="atan" else 1,16):
                for j in range(1,12):
                    t = F(i,j)
                    q = fallback(kind,t)
                    target = vector(kind,t)
                    got = {}
                    for m,c in q.items():
                        self.assertGreaterEqual(m,2)
                        u = F(1,m) if kind=="atan" else F(m+1,m-1)
                        for k,b in vector(kind,u).items():
                            got[k] = got.get(k,0)+c*b
                    self.assertEqual(target,{k:b for k,b in got.items() if b})

    def test_regression(self):
        p = solve("atan",[F(1,6),F(1,8)],dictionary("atan",256),extra=2)
        self.assertEqual(p["cost"],105)
        self.assertLess(p["cost"],5*terms(256,104))
        self.assertEqual(sorted(p["atoms"]),[57,68,117,239])

    def test_replay(self):
        path = Path(__file__).resolve().parents[1]/"results"/"e14_plans.json"
        for p in json.loads(path.read_text()):
            p["formulas"] = [{int(m):F(c) for m,c in row.items()} for row in p["formulas"]]
            self.assertEqual(len(p["targets"]),len(p["formulas"]))
            for t,(l,h) in zip(p["targets"],intervals(p)):
                a,b = reference(p["kind"],F(t))
                self.assertLessEqual(max(l,a),min(h,b))
                self.assertLessEqual(h-l,F(2,10**100))

    def test_five_atoms(self):
        from csd.shared_verify import check_identity
        vs = dictionary("atan",256)
        ts = [vs[2],vs[11]]
        weights = {m:terms(m,104) for m in vs}
        p = cover(ts,vs,weights,2)
        self.assertEqual(p["cost"],143)
        q = complete(ts,vs,weights,p)
        self.assertEqual(q["cost"],133)
        self.assertEqual(sorted(q["atoms"]),[50,57,73,239,255])
        for n,row in zip((2,11),q["formulas"]):
            self.assertTrue(all(c.denominator==1 for c in row.values()))
            self.assertTrue(check_identity(1,F(1,n),[(m,int(c)) for m,c in row.items()]))

    def test_domain(self):
        with self.assertRaises(ValueError):
            vector("log",0)
        self.assertIsNone(solve("atan",[1],dictionary("atan",2),extra=0))
        self.assertEqual(intervals(solve("log",[1],{})),[(0,0)])

