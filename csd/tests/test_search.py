import random
from fractions import Fraction as F
import pytest
from csd.search import (chebyshev_residual, lattice_search_linear, lp_minimax,
                        dual_lower_bound, walsh_lower_bound, walsh_rho)
from csd.certify import uniform_norm
from csd.polynomial import psub, pmul

TOL = F(1, 10**30)

def test_chebyshev_residuals_B_linear():
    P, r = chebyshev_residual([1, 1], 1, F(1), F(2))
    assert r == [F(1, 3), F(-2, 3)] and P == [F(2, 3)]
    P, r = chebyshev_residual([1, 1], 2, F(1), F(2))
    assert P == [F(16, 17), F(-8, 17)] and r == [F(1, 17), F(-8, 17), F(8, 17)]

def test_chebyshev_in_B_is_polynomial_in_B():
    P, r = chebyshev_residual([1, 1, 1], 1, F(1), F(3))
    assert P == [F(1, 2)]
    assert psub([1], pmul([1, 1, 1], P)) == r

def test_lattice_section_5_1():
    res = lattice_search_linear([1, 1, 1], Q=36, a_range=range(0, 73), b_range=range(-72, 73), tol=TOL)
    assert res["n_candidates"] == 10585
    assert res["best_value_lower"] == F(1, 12)
    assert res["best_value_upper"] - F(1, 12) <= TOL
    assert [F(33, 36), F(-22, 36)] in res["argmin"]

@pytest.mark.parametrize("D,expected", [(1, F(1, 3)), (2, F(1, 17)), (3, F(1, 99))])
def test_lp_recovers_chebyshev_optimum_for_linear_B(D, expected):
    res = lp_minimax([1, 1], list(range(D)))
    assert res["lower"] <= expected <= res["upper"]
    assert res["upper"] - res["lower"] <= expected * F(1, 10**6)

def test_dual_bound_is_valid_lower_bound():
    res = lp_minimax([1, 1, 1], [0, 1])
    rng = random.Random(1)
    for _ in range(50):
        P = [F(rng.randint(-200, 200), 100), F(rng.randint(-200, 200), 100)]
        lo, hi = uniform_norm(psub([1], pmul([1, 1, 1], P)), F(1, 10**12))
        assert hi >= res["lower"]

def test_walsh_bound():
    import mpmath
    assert abs(walsh_rho([1, 1]) - (3 + 2 * mpmath.sqrt(2))) < 1e-30
    for D, val in [(1, F(1, 3)), (2, F(1, 17)), (3, F(1, 99))]:
        assert walsh_lower_bound([1, 1], D) <= val

@pytest.mark.parametrize("D", [5, 7, 9, 12, 16])
def test_dual_certificate_high_degree(D):
    res = lp_minimax([1, 1, 1], list(range(D - 1)), basis="chebyshev")
    assert res["dual_ok"]
    assert res["upper"] - res["lower"] <= res["upper"] * F(1, 10**12)
