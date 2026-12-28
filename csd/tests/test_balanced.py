import unittest
from fractions import Fraction as F
from csd.balanced import function_dimension, signed_poles
from csd.cyclorank import verify, binary_basis, relations, defects


class BalancedTests(unittest.TestCase):
    def test_functions(self):
        a = (['1/2'],[1],1)
        self.assertEqual(function_dimension([a,a,([1],[1],1)]),1)
        self.assertEqual(function_dimension([([1],[2],1),([2],[3],1),
                                             ([1],[3],1),([1],[2],-1)]),2)
        self.assertEqual(function_dimension([([1]*5,[2]*5,1)]),5)
        with self.assertRaises(ValueError):
            function_dimension([([],[1],1)])

    def test_poles(self):
        v = [(1,1,1,0)]+[(3,-1,r,0) for r in range(1,4)]
        self.assertEqual(signed_poles("1/2",v)[1],[{1:12,2:-8,3:4,4:1}])
        self.assertFalse(signed_poles("2/3",v)[1])
        self.assertEqual(signed_poles("1/3",[(1,-1,1,j) for j in range(2)])[1],
                         [{2:1,1:3,0:-3}])
        for n in range(1,26):
            poles = [(n,1,r,0) for r in range(1,n+1)]
            self.assertEqual(len(signed_poles("1/2",poles)[1]),int(n%6==0))

    def test_certificate(self):
        self.assertEqual(verify()["inverse_norm_ceiling"],9)
        for n in range(2,121,2):
            if not 120%n:
                self.assertEqual(tuple(len(relations(n,q)) for q in (False,True)),
                                 defects(n))
        with self.assertRaises(ValueError):
            defects(3)

    def test_fourier(self):
        for n in (8,12,24,40,60,120):
            rows = binary_basis(n)
            self.assertEqual(len(rows),defects(n)[1])
            z = F(1,2**(n//2))
            h = 400//n+1
            sums = [sum(z**k/(n*k+r) for k in range(h)) for r in range(1,n+1)]
            for v in rows:
                tail = sum(map(abs,v))*z**h/(1-z)
                self.assertLessEqual(abs(sum(a*b for a,b in zip(sums,v))),tail)
                self.assertLess(tail,F(1,10**35))
