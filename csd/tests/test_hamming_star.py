from fractions import Fraction
from itertools import combinations, product
from math import comb
import unittest

from csd.hamming_star import digit_sum, minimum, profile, threshold
from csd.isoperimetry import minimum as grid_min


class StarTests(unittest.TestCase):
    def test_crossings(self):
        for m, target in enumerate(["3", "4", "4", "13/3", "21/5",
                                    "5", "16/3", "40/7", "17/3", "61/10"], 4):
            self.assertEqual(threshold(m), Fraction(target))
            self.assertEqual(profile(m)[-1][0], digit_sum(m))
            for q in range(2, 10):
                n = m + 7
                star = m*(1+n*(q-1)) - q*(m-1) - comb(m-1, 2)
                self.assertEqual(minimum(n, q, m)[0] == star, q <= threshold(m))

    def test_independent_grid(self):
        for n, q in [(3, 3), (3, 4), (4, 3), (4, 5), (5, 3), (6, 3), (7, 2)]:
            for m in range(1, n+2):
                value, witness = minimum(n, q, m)
                self.assertEqual(value, grid_min([q]*n, [[i] for i in range(n)], m)[0])
                hood = set()
                for mask in witness:
                    x = tuple(mask >> i & 1 for i in range(n))
                    for i in range(n):
                        for a in range(q):
                            hood.add(x[:i]+(a,)+x[i+1:])
                self.assertEqual(value, len(hood))

    def test_uncompressed(self):
        grid = list(product(range(3), repeat=3))
        balls = [sum(1 << j for j, y in enumerate(grid)
                     if sum(a != b for a, b in zip(x, y)) <= 1) for x in grid]
        self.assertEqual(minimum(3, 3, 4)[0],
                         min((a | b | c | d).bit_count()
                             for a, b, c, d in combinations(balls, 4)))

    def test_domain(self):
        self.assertEqual(minimum(0, 7, 1), (1, (0,)))
        self.assertIsNone(threshold(3))
        for args in [(2, 3, 4), (5, 1, 3), (5, 3, 0), (5, 3, False)]:
            with self.assertRaises(ValueError):
                minimum(*args)
