from fractions import Fraction as F
import mpmath
import pytest
from csd.evaluate import make_candidate, evaluate, partial_sums
from csd.normalize import CONSTANTS

mpmath.mp.dps = 60

def contains(iv, x):
    lo, hi = iv
    return mpmath.mpf(lo.numerator) / lo.denominator <= x <= mpmath.mpf(hi.numerator) / hi.denominator

@pytest.mark.parametrize("name", ["pi", "log2", "catalan", "zeta2", "zeta3", "zeta5"])
@pytest.mark.parametrize("mode", ["adaptive", "prior", "posterior"])
def test_enclosure_contains_reference(name, mode):
    c = CONSTANTS[name]
    cand = make_candidate(c.kappa, c.alpha, c.k, c.A, c.B, [F(2, 3)])  # r = (1-2x)/3
    res = evaluate(cand, F(1, 10**20), mode=mode)
    assert res["status"] == "ok"
    assert res["hi"] - res["lo"] <= 2 * F(1, 10**20)
    assert contains((res["lo"], res["hi"]), c.reference())

def test_remainder_identity_exact_small_N():
    # R_N = C - S_N equals kappa * int w A r^N / B: check S_N + R_N bracket via J_N for even N
    c = CONSTANTS["log2"]
    cand = make_candidate(c.kappa, c.alpha, c.k, c.A, c.B, [F(16, 17), F(-8, 17)])
    for N in (0, 2, 4, 6):
        S, J = partial_sums(cand, N)
        lo, hi = S + J / cand.B_upper, S + J / cand.B_lower
        assert contains((lo, hi), mpmath.log(2))

def test_zero_numerator_and_constant_denominator():
    cand = make_candidate(F(1), F(1), 0, [F(0)], [F(1), F(1)], [F(2, 3)])
    res = evaluate(cand, F(1, 10**10))
    assert res["lo"] == res["hi"] == 0
    cand = make_candidate(F(1), F(1), 1, [F(1)], [F(2)], [F(1, 2)])  # B const: r = 0
    res = evaluate(cand, F(1, 10**10))
    assert res["lo"] == res["hi"] == F(1, 2) and res["N"] <= 1

def test_divergent_candidate_rejected():
    with pytest.raises(ValueError):
        cand = make_candidate(F(1), F(1), 0, [F(1)], [F(1), F(1)], [F(1)])  # r = -x : q = 1
        evaluate(cand, F(1, 10**5))
