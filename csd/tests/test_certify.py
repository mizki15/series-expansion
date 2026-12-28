from fractions import Fraction as F
from csd.certify import bound_max, uniform_norm, certify_positive

TOL = F(1, 10**30)

def test_linear_residual_norm_is_one_third():
    lo, hi = uniform_norm([F(1, 3), F(-2, 3)], TOL)
    assert lo == F(1, 3) and F(1, 3) <= hi <= F(1, 3) + TOL

def test_interior_extremum_section_5_1():
    r = [F(3, 36), F(-11, 36), F(-11, 36), F(22, 36)]
    lo, hi = uniform_norm(r, TOL)
    assert lo == F(1, 12) and hi - F(1, 12) <= TOL
    # the interior minimum (1/12 - 11(10+7 sqrt7)/1944 ~ -0.07805) is enclosed
    L, U = bound_max([-c for c in r], 0, 1, TOL)
    assert F(7804, 100000) < L <= U < F(7806, 100000)

def test_interior_maximum_with_double_root():
    # p = -(x-1/3)^2 (x-2/3)^2 + 1/100 : max 1/100 at two interior points
    from csd.polynomial import pmul, padd
    q = pmul(pmul([F(-1, 3), 1], [F(-1, 3), 1]), pmul([F(-2, 3), 1], [F(-2, 3), 1]))
    p = padd([-c for c in q], [F(1, 100)])
    L, U = bound_max(p, 0, 1, TOL)
    assert L <= F(1, 100) <= U and U - L <= TOL

def test_positivity():
    m, M = certify_positive([1, 1, 1], TOL)
    assert m == 1 and M >= 3 and M - 3 <= TOL
    assert certify_positive([F(-1, 10), 1], TOL) is None       # sign change
    assert certify_positive([0, 1], TOL) is None               # endpoint zero
    m, _ = certify_positive([F(1, 10**12) + F(1, 4), -1, 1], TOL)  # (x-1/2)^2 + 1e-12
    assert 0 < m <= F(1, 10**12)

def test_residual_ge_one_detected():
    lo, hi = uniform_norm([1, -2], TOL)  # 1-2x : norm exactly 1
    assert lo == 1
    lo, hi = uniform_norm([F(3, 2), -3], TOL)  # norm 3/2
    assert lo == F(3, 2)
