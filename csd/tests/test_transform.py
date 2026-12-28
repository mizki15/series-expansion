import json
import random
import unittest
from fractions import Fraction as F
from pathlib import Path
from csd.evaluate import make_candidate, partial_sums
from csd.polynomial import pcompose, pderiv, pmul, ppow
from csd.transform import discover, plans

P = [F(98,99),F(-80,99),F(32,99)]


def example(h,a,k=0,alpha=1):
    return make_candidate(1,alpha,k,a,pcompose([1,1],h),pcompose(P,h))


class TransformTest(unittest.TestCase):
    def check_all(self,c):
        opts = list(plans(c))
        self.assertEqual(discover(c).score,min(o.score for o in opts))
        for n in (0,1,2,5):
            ref = partial_sums(c,n)
            for o in opts:
                self.assertEqual(ref,partial_sums(o.candidate,n),o.name)
        for mode in ("prior","posterior","adaptive"):
            outputs = [o.run(F(1,10**14),mode=mode) for o in opts]
            for key in ("N","lo","hi","value","method"):
                self.assertEqual(len({v[key] for v in outputs}),1)

    def test_compositions(self):
        for h,a,k,alpha in [(ppow([-1,2],4),[1,1],0,1),
                             (ppow([1,-1],4),[1],0,1),
                             (ppow([0,1],4),[0,0,1,0,0,0,1],2,F(2,3)),
                             ([0,0,3,-2],[0,6,-6],0,1),
                             (ppow([0,F(1,2),F(1,2)],2),[0,F(1,2),F(3,2),1],0,1)]:
            self.check_all(example(h,a,k,alpha))

    def test_random_polynomial(self):
        rng = random.Random(1717)
        for g in range(2,6):
            for _ in range(5):
                nums = [rng.randint(1,9) for i in range(g)]
                h = [0]+[F(i,sum(nums)) for i in nums]
                a = pmul(pderiv(h),pcompose([1,0,1],h))
                c = example(h,a)
                t = discover(c)
                self.assertTrue(t.name.startswith("poly("))
                self.assertEqual(t.candidate.A,[1,0,1])
                self.assertEqual(partial_sums(c,4),partial_sums(t.candidate,4))

    def test_exclusions(self):
        h = [0,F(1,2),F(1,2)]
        for c in [example(h,[1]),example(h,pderiv(h),1),
                  example(h,pderiv(h),0,F(1,2)),
                  make_candidate(1,1,0,pderiv(h),pcompose([1,1],h),[F(2,3),F(1,20)])]:
            self.assertFalse(any("poly" in o.name for o in plans(c)))

    def test_archive(self):
        paths = list((Path(__file__).resolve().parents[1]/"results"/"certificates").glob("*.json"))
        self.assertTrue(paths)
        for path in paths:
            d = json.loads(path.read_text(encoding="utf8"))
            i,e = d["integral"],d["enclosure"]
            c = make_candidate(i["kappa"],i["alpha"],i["log_power"],i["A"],i["B"],d["P"])
            v = discover(c).run(F(e["eps"]))
            for key in ("N","lo","hi","value"):
                self.assertEqual(v[key],F(e[key]))
