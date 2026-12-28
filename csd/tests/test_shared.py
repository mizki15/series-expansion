import json
import unittest
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from random import Random
from csd.shared import candidates, evaluate_plan, optimize, search, terms
from csd.shared_verify import verify, check_identity


class SharedTest(unittest.TestCase):
    def test_records(self):
        path = Path(__file__).resolve().parents[1]/"results"/"e12_shared.json"
        records = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(len(records),11)
        for s,count in [(1,3),(-1,4)]:
            group = [d for d in records if d["sign"]==s]
            ts = [F(d["t"]) for d in group]
            plan = search(s,ts,101)
            self.assertEqual(len({m for f in plan["formulas"] for m,c in f}),count)
            for d,t,f,(l,h) in zip(group,ts,plan["formulas"],evaluate_plan(s,plan,101)):
                self.assertTrue(verify(s,t,f,l,h,101))
                self.assertEqual([list(x) for x in f],d["formula"])
                self.assertEqual((l*d["factor"],h*d["factor"]),(F(d["lo"]),F(d["hi"])))

    def test_exhaustive(self):
        rng = Random(203)
        for _ in range(50):
            rows = [[tuple((m,1) for m in rng.sample(range(2,10),rng.randint(1,3)))
                     for _ in range(4)] for _ in range(4)]
            expected = min(sum(terms(m,51) for m in {k for f in choice for k,c in f})
                           for choice in product(*rows))
            self.assertEqual(optimize(rows,51)["terms"],expected)

    def test_reject(self):
        self.assertFalse(check_identity(1,1,[(5,4),(239,1)]))
        self.assertFalse(check_identity(1,1,[(5,36),(239,-9)]))
        self.assertFalse(check_identity(-1,F(1,2),[(3,1)]))
        self.assertFalse(verify(1,1,[(5,4),(239,-1)],0,0,100))
        with self.assertRaises(ValueError):
            evaluate_plan(1,dict(formulas=[[(2,25)]]),100)
        with self.assertRaises(ValueError):
            candidates(-1,[F(3,2)])

    def test_tail_minimal(self):
        for m,d in product((2,5,239,10000),(1,10,101,1001)):
            n = terms(m,d)
            def bound(i):
                return F(m*m,(2*i+1)*m**(2*i+1)*(m*m-1))
            self.assertLessEqual(bound(n),F(1,48*10**d))
            if n:
                self.assertGreater(bound(n-1),F(1,48*10**d))
