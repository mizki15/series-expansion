import json
import unittest
from fractions import Fraction as F
from pathlib import Path
from csd.recurrence import SparseMoments, direct_moment
from csd.evaluate import make_candidate, evaluate


class TestSparse(unittest.TestCase):
    def test_direct(self):
        for r in ([0], [F(1,3)], [1,0,-1], [1,0,0,2,0,0,-3], [2,1,-2]):
            for k in (0,1,2,4):
                alpha = F(2,3)
                js = [4,5,8,11,17]
                rec = SparseMoments(r, alpha, k, js)
                for n in range(6):
                    rows = rec.moments()
                    self.assertEqual(rec.project(rows),
                                     {j: direct_moment(r, alpha, k, j, n) for j in js})
                    rec.advance(rows)

    def test_stopping(self):
        # B and P have odd terms but BP is even. A alone misses one class.
        for a,b,p in [([1],[2,1],[F(1,2),F(-1,4)]),
                      ([0,0,0,1],[1,0,1],[F(2,3)]),
                      ([1],[1],[1]), ([0],[1,1],[F(2,3)])]:
            c = make_candidate(1,F(3,2),2,a,b,p)
            for mode in ("adaptive","prior","posterior"):
                args = c,F(1,10**18),mode
                d = evaluate(*args)
                s = evaluate(*args,sparse=True)
                for key in ("lo","hi","N","method","value"):
                    self.assertEqual(s[key],d[key])
                self.assertLessEqual(s["state_dim"],d["state_dim"])

    def test_replay(self):
        paths = sorted((Path(__file__).resolve().parents[1]/"results"/"certificates").glob("*.json"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path.name):
                data = json.loads(path.read_text(encoding="utf8"))
                i, enc = data["integral"], data["enclosure"]
                c = make_candidate(i["kappa"],i["alpha"],i["log_power"],i["A"],i["B"],data["P"])
                s = evaluate(c,F(enc["eps"]),sparse=True)
                for key in ("lo","hi","N","value"):
                    self.assertEqual(s[key],F(enc[key]))
                self.assertEqual(s["method"],enc["method"])

class TestFold(unittest.TestCase):
    def test_weight_and_partial_sums(self):
        from csd.fold import fold_symmetric
        from csd.evaluate import partial_sums
        c = make_candidate(1,3,0,[1,1],[2,-4,4],[F(2,3)])
        f = fold_symmetric(c)
        self.assertEqual(f.A,[F(3,8),F(5,8)])
        for n in range(10):
            self.assertEqual(partial_sums(c,n),partial_sums(f,n))

    def test_reject(self):
        from csd.fold import fold_symmetric
        for a,k,b,p in [(F(1,2),0,[1],[1]),(1,1,[1],[1]),
                        (1,0,[1,1],[1]),(1,0,[1],[1,1])]:
            with self.assertRaises(ValueError):
                fold_symmetric(make_candidate(1,a,k,[1],b,p))
