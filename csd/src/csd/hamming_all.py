"""Exact minimizers, including ties, for mixed Hamming spaces (small inputs)."""
from itertools import combinations, product
from math import prod


def _distance(x, y):
    return sum(a != b for a, b in zip(x, y))


def _line(x, i):
    return x[:i] + x[i+1:]


def _ideals(d, m):
    # A point with a coordinate >= m cannot occur in an m-point ideal.
    def visit(p, frontier):
        if len(p) == m:
            yield frozenset(p)
            return
        for x in frontier:
            child = p | {x}
            nxt = {y for y in frontier if y > x}
            for i, a in enumerate(x):
                if a + 1 >= d[i]:
                    continue
                y = x[:i] + (a+1,) + x[i+1:]
                if all(y[:j] + (v-1,) + y[j+1:] in child
                       for j, v in enumerate(y) if v):
                    nxt.add(y)
            yield from visit(child, nxt)
    yield from visit(set(), {(0,)*len(d)})


def _undo(d, r, p, i):
    if i < 0:
        yield p
        return
    lines = {}
    for x in p:
        lines.setdefault(_line(x, i), set()).add(x[i])
    bases = tuple(lines)
    sizes = tuple(len(lines[b]) for b in bases)
    if any(lines[b] != set(range(k)) for b, k in zip(bases, sizes)):
        return
    # Only projected points at distance exactly r impose a condition.
    constraints = set()
    for z in product(*(range(v) for v in _line(d, i))):
        ds = [_distance(z, b) for b in bases]
        if min(ds) == r:
            near = [j for j, t in enumerate(ds) if t == r]
            top = max(near, key=sizes.__getitem__)
            constraints.update((j, top) for j in near if j != top)
    # Earlier axes must still be compressed. Along these directions
    # the fiber at the higher base must be a subset of the lower one.
    index = {b: j for j, b in enumerate(bases)}
    for j, b in enumerate(bases):
        for k in range(i):
            if b[k]:
                prev = b[:k] + (b[k]-1,) + b[k+1:]
                if prev not in index:
                    return
                constraints.add((j, index[prev]))
    checks = [[] for _ in bases]
    for a, b in constraints:
        checks[max(a, b)].append((a, b))
    chosen = []

    def solve(j):
        if j == len(bases):
            original = frozenset(b[:i] + (v,) + b[i:]
                                 for b, values in zip(bases, chosen) for v in values)
            yield from _undo(d, r, original, i-1)
            return
        for values in combinations(range(d[i]), sizes[j]):
            chosen.append(frozenset(values))
            if all(chosen[a] <= chosen[b] for a, b in checks[j]):
                yield from solve(j+1)
            chosen.pop()
    yield from solve(0)


def classify(degrees, m, radius=1):
    """Return (minimum closed volume, iterator of all labelled minimizers).

    Each result is a frozenset of tuples. No isometry quotient. The search
    is exponential and uses recursion. Intended for small finite products.
    """
    d = tuple(degrees)
    if not d or any(type(x) is not int or x < 2 for x in d):
        raise ValueError("nonempty alphabet sizes >= 2 required")
    if type(m) is not int or not 1 <= m <= prod(d):
        raise ValueError("invalid cardinality")
    if type(radius) is not int or radius < 0:
        raise ValueError("invalid radius")
    grid = tuple(product(*(range(v) for v in d)))
    if not radius or radius >= len(d):
        return (m if not radius else len(grid),
                (frozenset(p) for p in combinations(grid, m)))
    balls = {}
    winners = []
    best = len(grid) + 1
    for p in _ideals(d, m):
        hood = 0
        for x in p:
            if x not in balls:
                balls[x] = sum(1 << j for j, y in enumerate(grid)
                               if _distance(x, y) <= radius)
            hood |= balls[x]
        value = hood.bit_count()
        if value < best:
            best, winners = value, []
        if value == best:
            winners.append(p)
    return best, (s for p in winners for s in _undo(d, radius, p, len(d)-1))
