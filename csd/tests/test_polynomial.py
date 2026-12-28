from fractions import Fraction as F
from csd.polynomial import ptrim, pdeg, padd, psub, pmul, ppow, peval, pderiv, pcompose, nonconst_gcd

def test_trim_and_degree():
    assert ptrim([1, 2, 0, 0]) == [1, 2]
    assert pdeg([0]) == -1 and pdeg([5]) == 0 and pdeg([1, 0, 3]) == 2

def test_arithmetic_identities():
    a, b = [F(1), F(1)], [F(1), F(-1)]
    assert pmul(a, b) == [1, 0, -1]
    assert psub(padd(a, b), b) == a
    assert ppow(a, 3) == [1, 3, 3, 1]
    assert peval([F(3), F(-11), F(-11), F(22)], F(1)) == 3
    assert pderiv([1, 2, 3]) == [2, 6]
    assert pcompose([0, 0, 1], [1, 1]) == [1, 2, 1]

def test_gcd_of_exponents():
    assert nonconst_gcd([1, 0, 2, 0, 5]) == 2
    assert nonconst_gcd([1, 1, 1]) == 1
    assert nonconst_gcd([7]) == 0
