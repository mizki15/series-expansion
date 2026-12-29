"""Exact small-grid product dimensions for sums of disjoint Galois subfields."""
from itertools import product
from math import prod


def minimum(degrees, faces, ell):
    """Return sharp dimension, full copies, residual witness and ideals visited.

    faces lists allowed sets of coordinates (zero based). Nonempty families
    only. Enumerates order ideals of the residual size, exponential in general.
    """
    degrees = tuple(degrees)
    if any(type(d) is not int or d < 1 for d in degrees):
        raise ValueError("positive integer degrees required")
    if type(ell) is not int or ell < 0:
        raise ValueError("nonnegative integer dimension required")
    faces = tuple(frozenset(s) for s in faces)
    if not faces or any(type(i) is not int or not 0 <= i < len(degrees)
                        for s in faces for i in s):
        raise ValueError("invalid family")
    size = prod(degrees)
    copies, rem = divmod(ell, size)
    if rem == 0:
        return ell, copies, (), 1
    points = list(product(*(range(d) for d in degrees)))
    strides = [prod(degrees[i+1:]) for i in range(len(degrees))]
    parents, balls = [], []
    for j, x in enumerate(points):
        parents.append(sum(1 << (j-strides[i]) for i, a in enumerate(x) if a))
        ball = 0
        for s in faces:
            start = j - sum(x[i]*strides[i] for i in s)
            for delta in product(*(range(degrees[i]) for i in sorted(s))):
                k = start + sum(a*strides[i] for a, i in zip(delta, sorted(s)))
                ball |= 1 << k
        balls.append(ball)
    best, witness, visited = size+1, (), 0
    stack = [(0, 0, 0, rem)]
    while stack:
        start, chosen, hood, left = stack.pop()
        if not left:
            visited += 1
            if hood.bit_count() < best:
                best = hood.bit_count()
                witness = tuple(x for i, x in enumerate(points) if chosen >> i & 1)
            continue
        for j in range(size-left, start-1, -1):
            if not parents[j] & ~chosen:
                stack.append((j+1, chosen | (1 << j), hood | balls[j], left-1))
    return copies*size + best, copies, witness, visited
