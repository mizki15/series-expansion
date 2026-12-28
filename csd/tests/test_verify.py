import copy
from fractions import Fraction as F
import pytest
from csd.normalize import CONSTANTS
from csd.export import make_certificate
from csd.verify import verify_certificate

@pytest.fixture(scope="module")
def cert():
    c = CONSTANTS["catalan"]
    return make_certificate(c, [F(16, 17), F(-8, 17)], F(1, 10**30))

def test_valid_certificate_accepted(cert):
    ok, msgs = verify_certificate(cert)
    assert ok, msgs

@pytest.mark.parametrize("field,mutate", [
    ("q_upper", lambda c: c.__setitem__("q_upper", "1/18")),
    ("P", lambda c: c.__setitem__("P", ["16/17", "-7/17"])),
    ("lo", lambda c: c["enclosure"].__setitem__("lo", str(F(c["enclosure"]["lo"]) + F(1, 10**25)))),
    ("hi", lambda c: c["enclosure"].__setitem__("hi", str(F(c["enclosure"]["hi"]) - F(1, 10**25)))),
    ("B_lower", lambda c: c.__setitem__("B_lower", "11/10")),
    ("B", lambda c: c["integral"].__setitem__("B", ["1", "2"])),
])
def test_tampered_certificate_rejected(cert, field, mutate):
    bad = copy.deepcopy(cert)
    mutate(bad)
    ok, msgs = verify_certificate(bad)
    assert not ok, field

def test_prior_method_certificate(cert):
    c = CONSTANTS["log2"]
    cp = make_certificate(c, [F(2, 3)], F(1, 10**15), mode="prior")
    assert cp["enclosure"]["method"] == "prior"
    assert verify_certificate(cp)[0]

def test_interior_extremum_certificate_verifies():
    from csd.search import lp_minimax
    from csd.polynomial import ptrim
    c = CONSTANTS["pi_3sqrt3"]
    lp = lp_minimax(c.B, [0, 1, 2], basis="chebyshev")
    P = ptrim([x.limit_denominator(10**4) for x in lp["P"]])
    ok, msgs = verify_certificate(make_certificate(c, P, F(1, 10**20)))
    assert ok, msgs
