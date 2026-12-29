import unittest
from itertools import combinations, product
from random import Random

from sympy import Matrix

from csd.isoperimetry import minimum


class IsoperimetryTests(unittest.TestCase):
    def test_paper(self):
        for ell, b in enumerate([0, 15, 24, 33, 38, 46, 51, 59, 64, 69, 75]):
            self.assertEqual(minimum([2, 3, 3, 5, 6], [[i] for i in range(5)], ell)[0], b)

    def test_direct(self):
        # No compression or packing in this independent enumeration.
        for d, faces, copies in [((2, 3), [(0,), (1,)], 2),
                                 ((2, 2, 3), [(0, 1), (1, 2)], 1),
                                 ((2, 2, 2), [(0,), (1,), (2,)], 2)]:
            grid = list(product(*(range(k) for k in (*d, copies))))
            masks = [sum(1 << j for j, y in enumerate(grid)
                         if any(all(x[i] == y[i] or i in s for i in range(len(x)))
                                for s in faces)) for x in grid]
            for ell in range(len(grid)+1):
                def count(indices):
                    union = 0
                    for i in indices:
                        union |= masks[i]
                    return union.bit_count()
                self.assertEqual(minimum(d, faces, ell)[0],
                                 min(map(count, combinations(range(len(grid)), ell))))

    def test_mixed_vectors(self):
        # Two copies of Q(sqrt(2),sqrt(3),sqrt(5)), including non-coordinate X.
        rng = Random(27)
        primes = (2, 3, 5)
        def times(row, i):
            return [row[j ^ (1 << i)] * (1 if j >> i & 1 else primes[i])
                    for j in range(16)]
        for ell in range(1, 17):
            bound = minimum([2]*3, [[0], [1], [2]], ell)[0]
            for _ in range(4):
                rows = [[int(i == j) if j < ell else rng.randrange(-1, 2)
                         for j in range(16)] for i in range(ell)]
                expanded = rows + [times(row, i) for row in rows for i in range(3)]
                self.assertGreaterEqual(Matrix(expanded).rank(), bound)

    def test_invalid(self):
        for args in [([0], [[]], 1), ([2], [], 1), ([2], [[1]], 1), ([2], [[]], -1)]:
            with self.assertRaises(ValueError):
                minimum(*args)
