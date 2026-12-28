import random
from fractions import Fraction as F
import pytest
from csd.recurrence import MomentRecurrence, initial_moment, direct_moment

def test_initial_moment():
    assert initial_moment(F(1), 0, 0) == 1
    assert initial_moment(F(1, 2), 1, 2) == F(2) / F(3, 2) ** 3
    assert initial_moment(F(2, 3), 0, 4) == 24 / F(2, 3) ** 5

@pytest.mark.parametrize("alpha", [F(1), F(1, 2), F(2, 3)])
@pytest.mark.parametrize("k", [0, 1, 2, 4])
def test_recurrence_matches_direct_expansion(alpha, k):
    rng = random.Random(hash((alpha, k)) & 0xffff)
    for d in (1, 2, 3):
        r = [F(rng.randint(-9, 9), rng.randint(1, 9)) for _ in range(d)] + [F(rng.choice([-1, 1]) * rng.randint(1, 9), rng.randint(1, 9))]
        maxj = 2 * d + 2
        rec = MomentRecurrence(r, alpha, k, maxj)
        for n in range(6):
            M = rec.moments()
            for h in range(k + 1):
                for j in range(maxj + 1):
                    assert M[h][j] == direct_moment(r, alpha, h, j, n), (d, n, h, j)
            rec.advance(M)

def test_residual_vanishing_at_one():
    r = [F(1, 2), F(-1, 2)]  # r(1) = 0: boundary term vanishes
    rec = MomentRecurrence(r, F(1), 1, 4)
    for n in range(5):
        M = rec.moments()
        assert all(M[h][j] == direct_moment(r, F(1), h, j, n) for h in range(2) for j in range(5))
        rec.advance(M)

@pytest.mark.parametrize("r", [[F(1, 3)], [F(0)], [F(-2, 5)]])
def test_constant_and_zero_residual(r):
    rec = MomentRecurrence(r, F(1, 2), 2, 3)
    for n in range(4):
        M = rec.moments()
        assert all(M[h][j] == direct_moment(r, F(1, 2), h, j, n) for h in range(3) for j in range(4))
        rec.advance(M)
