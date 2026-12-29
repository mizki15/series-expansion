from itertools import combinations, product
import unittest

from csd.hamming_all import classify
from csd.hamming_shift import certificate, scan
from csd.hamming_star import profile, threshold


def direct(d, m, r):
    grid = list(product(*(range(q) for q in d)))
    balls = [sum(1 << j for j, y in enumerate(grid)
                 if sum(a != b for a, b in zip(x, y)) <= r) for x in grid]
    best, winners = len(grid)+1, set()
    for indices in combinations(range(len(grid)), m):
        mask = 0
        for i in indices:
            mask |= balls[i]
        v = mask.bit_count()
        if v < best:
            best, winners = v, set()
        if v == best:
            winners.add(frozenset(grid[i] for i in indices))
    return best, winners


class AllTests(unittest.TestCase):
    def test_direct(self):
        cases = [(d, m, r) for d in [(2, 3), (2, 2, 3), (2, 2, 2)]
                 for m in range(1, 1+len(list(product(*(range(x) for x in d)))))
                 for r in range(len(d)+1)]
        cases.extend([((3, 3, 3), 4, 1), ((3, 3, 3), 5, 1),
                      ((2, 3, 4), 4, 1), ((2, 3, 4), 4, 2), ((3, 3), 5, 1)])
        for d, m, r in cases:
            with self.subTest(d=d, m=m, r=r):
                best, expect = direct(d, m, r)
                value, it = classify(d, m, r)
                actual = list(it)
                self.assertEqual((value, len(actual)), (best, len(expect)))
                self.assertEqual(set(actual), expect)

    def test_two_shapes(self):
        # At m=4,q=3: 27 centres times 8 directions and 3*3*3^2 squares.
        v, it = classify([3]*3, 4)
        counts = {}
        for p in it:
            edges = sum(sum(a != b for a, b in zip(x, y)) == 1
                        for x, y in combinations(p, 2))
            counts[edges] = counts.get(edges, 0)+1
        self.assertEqual((v, counts), (16, {3: 216, 4: 81}))

    def test_shifted(self):
        profiles, _ = scan(12)
        for m in range(1, 13):
            self.assertEqual(profiles[m], {e: c for e, c, _ in profile(m)})
        for m, _, q, gap in certificate(25):
            if m <= 12:
                self.assertEqual(q, threshold(m))
            if gap is not None:
                self.assertGreater(gap, 0)

    def test_domains(self):
        for args in [([], 1), ([1], 1), ([2], 0), ([2], 3), ([2], 1, -1)]:
            with self.assertRaises(ValueError):
                classify(*args)
