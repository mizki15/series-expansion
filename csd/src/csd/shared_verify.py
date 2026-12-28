"""Independent rational verification of identities and interval containment."""
from fractions import Fraction as F


def check_identity(sign,t,formula):
    t = F(t)
    if sign not in (-1,1) or t<=0 or (sign==-1 and t>=1):
        return False
    if any(type(m)!=int or m<2 or type(c)!=int for m,c in formula):
        return False
    if sign==-1:
        ratio = F(1)
        for m,c in formula:
            ratio *= F(m+1,m-1)**c
        return ratio == (1+t)/(1-t)
    # Multiply Gaussian integers; positive real part fixes the ray.
    a,b = 1,0
    bound = F(0)
    for m,c in formula:
        u = 1 if c>0 else -1
        for _ in range(abs(c)):
            a,b = m*a-u*b,m*b+u*a
        bound += F(abs(c),m)
    return a>0 and b==t*a and bound<3


def verify(sign,t,f,lo,hi,digits):
    if not check_identity(sign,F(t),f) or not 0<=hi-lo<=F(2,10**digits):
        return False
    # More terms than the production run, rational sums, no fixed-point arithmetic.
    lower = upper = F(0)
    for m,c in f:
        x = F(1,m)
        term,s,j = x,F(0),0
        while abs(term)>F(1,10**(digits+12)):
            s += term/(2*j+1)
            j += 1
            term *= -sign*x*x
        error = abs(c*term)/(1-x*x)
        lower += c*s-error
        upper += c*s+error
    return lo<=lower<=upper<=hi
