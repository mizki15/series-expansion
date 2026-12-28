from fractions import Fraction as F
from unittest import TestCase
from csd.paired import params,outputs,pair,triangular,plan,prefix,select
from csd.space import vector
from csd.space_verify import reference


class PairedTest(TestCase):
    def test_direct(self):
        for k in [F(1),F(2),F(4),F(6),F(8,3),F(107,4),F(118)]:
            self.assertEqual(params(k),params(2/k))
            m,n,q = params(k)
            self.assertEqual(n*n-m*m,2)
            for kind,t,(mid,r) in zip(["atan","log"],outputs(k),pair(k,50)):
                a,b = reference(kind,t,50)
                self.assertLessEqual(max(a,mid-r),min(b,mid+r))
                self.assertLessEqual(r,F(1,10**50))

    def test_prime_prefix(self):
        ps = prefix(1000)
        ks = triangular(ps)
        self.assertEqual(len(ks),len(ps)+1)
        plan(ps,ks)
        for p,k in zip(ps[2:],ks[3:]):
            angle,z = outputs(k)
            for kind,t in [("atan",angle),("log",z)]:
                v = vector(kind,t)
                self.assertEqual(max(v),p)
                self.assertEqual(abs(v[p]),1)

    def test_obstruction(self):
        for a in range(1,50):
            for b in range(1,20):
                z = outputs(F(a,b))[1]
                self.assertTrue(all(p%4==1 for p in vector("log",z)))

    def test_pi_relation(self):
        s = {}
        for k,c in [(2,3),(4,-1),(6,1)]:
            for p,v in vector("atan",outputs(k)[0]).items():
                s[p] = s.get(p,0)+c*v
        self.assertEqual({p:v for p,v in s.items() if v},{2:4})
