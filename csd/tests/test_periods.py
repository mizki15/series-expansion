import unittest
from fractions import Fraction as F
from csd.periods import ranks, classify, reflected, stuffle, coordinates


class PeriodTests(unittest.TestCase):
    def test_levels(self):
        for m,n,rank in [(6,10,2),(4,6,1),(8,12,4),(9,15,12),(5,5,2)]:
            blocks = [[(m,2),(n,3)]]
            self.assertEqual(ranks(blocks),{5:rank})
            self.assertEqual(classify(blocks)[0],rank)

    def test_intersections(self):
        a = [(3,2),(5,4)]
        b = [(3,3),(5,3)]
        self.assertEqual(ranks([a,b]),{6:4})
        self.assertEqual(ranks([a,b,[(15,6)],[(15,2)],a]),{2:4,6:4})
        self.assertEqual(ranks([[(3,3)],[(4,3)]]),{3:2})
        self.assertEqual(ranks([[(3,2)],[(4,2)]]),{2:1})
        for block in ([],[(1,2)],[(3,1)]):
            with self.assertRaises(ValueError):
                ranks([block])

    def test_coordinates(self):
        blocks = [[(3,2),(5,2)],[(15,4)]]
        rank,rels = classify(blocks)
        self.assertEqual((rank,len(rels)),(4,2))
        rows = dict(coordinates(blocks))
        for rel in rels:
            for k in set().union(*rows.values()):
                self.assertEqual(sum(c*rows[i].get(k,0) for i,c in rel.items()),0)
        # R(3,2,1)=(1-1/9)*zeta(2), divided by (2*pi*i)^2.
        a,b,c = reflected(3,2,1,3)
        self.assertEqual((a-c,b-c),(F(-1,27),0))

    def test_nested_truncated(self):
        N = 22
        for qs in [(3,5),(4,6),(5,5),(6,9,3)]:
            block = [(q,2+i%2) for i,q in enumerate(qs)]
            residues = [1]*len(qs)
            lhs = F(1)
            for q,s in block:
                lhs *= sum(F((n%q==1)+(-1)**s*(n%q==q-1),n**s)
                           for n in range(1,N+1))
            rhs = F(0)
            for word,c in stuffle(block,residues).items():
                row = [F(1)]*(N+1)
                for q,a,s in reversed(word):
                    prev,row = row,[F(0)]
                    for n in range(1,N+1):
                        row.append(row[-1]+(prev[n-1]/n**s if n%q==a else 0))
                rhs += c*row[-1]
            self.assertEqual(lhs,rhs)


    def test_general(self):
        from csd.periods import unit_lift, bounds
        self.assertEqual(unit_lift(1,0,2,6),{1:F(3,2),5:F(3,2)})
        self.assertEqual(unit_lift(3,1,2,6),{1:F(16,15),5:F(4,15)})
        z = [(1,1,0,2)]
        self.assertEqual(bounds([z,[(1,3,1,2),(1,3,2,2)]]),(1,1))
        self.assertEqual(bounds([[(1,1,0,3)]]),(0,1))
        self.assertEqual(bounds([[(1,5,a,s)] for a in range(1,5)
                                 for s in (2,3)]),(4,8))
        self.assertEqual(bounds([[(1,5,1,3),(-1,5,4,3)],z]),(2,2))

