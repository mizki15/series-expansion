"""Independent fixed-point interval checks via direct Taylor series after range reduction."""
from fractions import Fraction as F


def reference(kind,t,digits=100):
    t = F(t)
    unit = 10**(digits+16)

    def small(x):
        assert 0<=x<=F(1,2)
        # Downward rounding per signed term; residual <= 2*next power.
        p,j,s = x,0,0
        while p*unit>1:
            sign = 1 if kind=="log" or j%2==0 else -1
            s += (sign*p*unit)//(2*j+1)
            p *= x*x
            j += 1
        return (s-2,s+j+2)

    def add(a,b):
        return a[0]+b[0],a[1]+b[1]

    def mul(k,a):
        return tuple(sorted((k*a[0],k*a[1])))

    if kind=="log":
        if t<=0:
            raise ValueError("log domain")
        n = 0
        while t<1:
            t *= 2
            n -= 1
        while t>=2:
            t /= 2
            n += 1
        pair = add(mul(2*n,small(F(1,3))),mul(2,small((t-1)/(t+1))))
    elif kind=="atan":
        quarter = add(small(F(1,2)),small(F(1,3)))
        def angle(z):
            if z>1:
                return add(mul(2,quarter),mul(-1,angle(1/z)))
            if z>F(1,2):
                return add(quarter,mul(-1,small((1-z)/(1+z))))
            return small(z)
        pair = mul(-1 if t<0 else 1,angle(abs(t)))
    else:
        raise ValueError(kind)
    return tuple(F(x,unit) for x in pair)

