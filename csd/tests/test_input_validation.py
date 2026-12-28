from fractions import Fraction as F
import pytest
from csd.evaluate import make_candidate

def test_negative_numerator_rejected():
    with pytest.raises(ValueError):
        make_candidate(F(1), F(1), 0, [F(-1, 2), F(1)], [F(1), F(1)], [F(2, 3)])
