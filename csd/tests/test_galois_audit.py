"""Independent rational computations in Q(cuberoot(2),sqrt(-3),sqrt(5))."""
from itertools import combinations
from random import Random
import unittest
from sympy import Matrix


def multiply(row, k):
    # Basis t^i u^j v^h ordered by i+3*j+6*h, t^3=2, u^2=-3, v^2=5.
    out = [0]*12
    for a, coeff in enumerate(row):
        x = a % 3 + k % 3
        y = a//3 % 2 + k//3 % 2
        z = a//6 + k//6
        out[x % 3 + 3*(y % 2) + 6*(z % 2)] = coeff*2**(x//3)*(-3)**(y//2)*5**(z//2)
    return out


class NonabelianTests(unittest.TestCase):
    def test_all_rules_one_witness(self):
        # F1 has group S3 with unique quadratic subfield Q(sqrt(-3)).
        # F2=Q(sqrt(5)). Only the two singleton rules and their union
        # are nontrivial on nonzero inputs in one copy.
        rng = Random(29)
        for m in range(1, 13):
            possible = set()
            for p in combinations(range(12), m):
                r = len({x//6 for x in p})
                c = len({x % 6 for x in p})
                possible.add((6*r, 2*c, 6*r+2*c-r*c))
            for _ in range(3):
                indices = rng.sample(range(12), m)
                rows = [[int(i == j) if j in indices else rng.choice([0, 0, 0, -1, 1])
                         for j in range(12)] for i in indices]
                a = [multiply(x, k) for x in rows for k in range(6)]
                b = rows + [multiply(x, 6) for x in rows]
                ranks = tuple(Matrix(z).to_DM().rank() for z in (a, b, a+b))
                self.assertTrue(any(all(x <= y for x, y in zip(w, ranks))
                                    for w in possible))


class FiniteFieldTests(unittest.TestCase):
    def test_every_binary_subspace(self):
        # Tensor basis of F4 and F8 over F2. Use the companion maps of
        # X^2+X+1 and X^3+X+1, both irreducible since they have no root.
        def times(v, images):
            w = 0
            for i, image in enumerate(images):
                if v >> i & 1:
                    w ^= image
            return w

        def rank(rows):
            pivots = {}
            for x in rows:
                while x:
                    i = x.bit_length()
                    if i not in pivots:
                        pivots[i] = x
                        break
                    x ^= pivots[i]
            return len(pivots)

        def spaces(m):
            for p in combinations(range(6), m):
                free = [(i, j) for i, k in enumerate(p)
                        for j in range(k+1, 6) if j not in p]
                for mask in range(1 << len(free)):
                    rows = [1 << k for k in p]
                    for bit, (i, j) in enumerate(free):
                        rows[i] |= ((mask >> bit) & 1) << j
                    yield rows

        # Basis 1,a,b,ab,b^2,ab^2. Compare the entire simultaneous
        # Pareto profile, including equality constructions.
        count = 0
        for m in range(7):
            grid = set()
            for p in combinations(range(6), m):
                r = len({i//2 for i in p})
                c = len({i % 2 for i in p})
                grid.add((2*r, 3*c, 2*r+3*c-r*c))
            seen = set()
            for rows in spaces(m):
                count += 1
                ar = rows + [times(x, [2, 3, 8, 12, 32, 48]) for x in rows]
                b = [4, 8, 16, 32, 5, 10]
                br = rows + [times(x, b) for x in rows]
                br += [times(times(x, b), b) for x in rows]
                dims = rank(ar), rank(br), rank(ar+br)
                seen.add(dims)
                self.assertTrue(any(all(x <= y for x, y in zip(g, dims))
                                    for g in grid))
            self.assertLessEqual(grid, seen)
        self.assertEqual(count, 2825)
