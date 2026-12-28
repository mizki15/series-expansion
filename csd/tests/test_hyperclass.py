from fractions import Fraction as F
from itertools import product

from random import Random
from unittest import TestCase
from csd.hyperclass import (Series, classify, core, sections, signature, reduce_weight,
                            log_angle_moment, peval, Span)
from csd.hyperclass import moment_dimension, _classify_block
from csd.paired import prefix,triangular,params


class HyperTest(TestCase):
    def test_mixed_gap(self):
        h = F(1,2)
        cs = classify([Series((),(1,)),Series((),(1,),-1),
                       Series((),(1,h),F(1,4)),Series((),(1,h+1),F(1,4))])
        self.assertEqual(cs.rank_with_one,3)
        self.assertEqual(cs.relations,[{3:1,1:-h,2:-h},{4:1,1:-h,2:h}])

    def test_boundary(self):
        s = Series((),(2,))
        self.assertEqual(classify([s,Series((),(1,))]).relations,[{2:1,1:-1,0:-1}])
        self.assertEqual(classify([Series((2,),(1,1),-1)]).coordinates,[{}])
        self.assertEqual(classify([Series((),(1,),3,(0,0,1))]).coordinates,[{1:12}])
        for a,b in [((),()),((1,),(1,)),((),(0,)),((),(-1,))]:
            with self.assertRaises(ValueError):
                Series(a,b)

    def test_repeated_poles(self):
        seq = [Series((1,)*j,(1,)+(2,)*j) for j in range(7)]
        self.assertEqual(classify(seq).rank_with_one,7)
        self.assertEqual(classify(seq).relations,[{2:1,1:-1,0:1}])
        self.assertEqual(classify(seq).ambient_with_one,7)

    def test_random_core(self):
        rng = Random(20)
        for _ in range(100):
            g = []
            for i in range(4):
                a = [F(rng.randrange(6)*2+1,2),F(rng.randrange(1,6))]
                b = [F(rng.randrange(6)*2+1,2) for j in range(2)]+[F(rng.randrange(1,6))]
                g.append(Series(a,b,-2,[1,2,-3]))
            self.assertEqual(len(set(map(signature,g))),1)
            s,ws = core(g)
            self.assertEqual(moment_dimension(g),len(s.beta))
            self.assertFalse(any((a-b).denominator==1 and a>=b for a,b in product(s.alpha,s.beta)))
            for u,w in zip(g,ws):
                t = v = F(1)
                c,r,f = reduce_weight(s,w)
                diff = F(0)
                for n in range(12):
                    self.assertEqual(t*peval(u.weight,n),v*peval(w,n))
                    diff += t*peval(u.weight,n)-v*peval(r,n)
                    t *= u.ratio(n)
                    v *= s.ratio(n)
                self.assertEqual(diff,c+v*peval(f,12)*product_at(s.beta,11))

    def test_stride_optimization(self):
        for z in (1,-1,2):
            seq = [Series((),(1,)*h,u) for h in (1,2,3) for u in (z,F(1,h**h),-1)]
            self.assertEqual(classify(seq).relations,_classify_block(seq).relations)

    def test_subseries(self):
        s = Series((F(1,3),),(1,2),F(-2,3),(1,0,2))
        for h in range(1,7):
            seq = list(sections(s,h))
            vs = [F(1)]*h
            t = F(1)
            for n in range(36):
                k,r = divmod(n,h)
                self.assertEqual(t*peval(s.weight,n),vs[r]*peval(seq[r].weight,k))
                vs[r] *= seq[r].ratio(k)
                t *= s.ratio(n)

    def test_angles(self):
        for t in [F(1,7),F(1),F(2),F(17,3)]:
            self.assertEqual(log_angle_moment("atan",t,[(1-t*t)/2,1]),{"one":t/2})
        for p in (13,37,97):
            ps = prefix(p)
            sp = Span()
            sp.add({"one":1},0)
            for k in triangular(ps):
                m,n,q = params(k)
                for kind,t in [("atan",1/m),("half",n)]:
                    sp.add(log_angle_moment(kind,t),(kind,k))
            self.assertEqual(len(sp.rows),2*len(ps)+2)


def product_at(xs,n):
    value = F(1)
    for x in xs:
        value *= n+x
    return value


class StandardTest(TestCase):
    def test_finite(self):
        from csd.hyperclass import classify_standard
        c = classify_standard([((-3,),(),2), ((),(),0), ((),(),1)])
        self.assertEqual(c.rank_with_one,2)
        self.assertEqual(c.coordinates[:2],[{0:-1},{0:1}])
        with self.assertRaises(ValueError):
            classify_standard([((),(0,),1)])

    def test_negative_parameters(self):
        from csd.hyperclass import standard
        start,t = standard((F(-3,2),),(F(-1,3),),2,(1,1))
        term,s = F(1),F(0)
        v = F(1)
        for n in range(16):
            s += term*(1+n)
            term *= 2*(n-F(3,2))/((n-F(1,3))*(n+1))
            if n>=2:
                start += v*peval(t.weight,n-2)
                v *= t.ratio(n-2)
                self.assertEqual(start,s)
