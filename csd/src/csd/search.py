"""Residual search: Chebyshev-in-B baseline, certified lattice search, LP minimax with
exact dual (de la Vallee Poussin type) lower bounds, and the Bernstein-Walsh bound."""
from fractions import Fraction
from math import inf
import mpmath
import numpy as np
from .polynomial import ptrim, pdeg, padd, psub, pmul, pscale, pcompose, peval
from .certify import uniform_norm

# ---------------------------------------------------------------- Chebyshev in B

def cheb_T(ell, s):
    """T_ell(s(u)) as a polynomial (s is a polynomial)."""
    T0, T1 = [Fraction(1)], ptrim(s)
    if ell == 0:
        return T0
    for _ in range(ell - 1):
        T0, T1 = T1, psub(pscale(pmul(s, T1), 2), T0)
    return T1


def chebyshev_residual(B, ell, m, M):
    """Section 4.2: r = T_ell((M+m-2B)/(M-m)) / T_ell((M+m)/(M-m)), P = (1-r)/B."""
    B, m, M = ptrim(B), Fraction(m), Fraction(M)
    s = [(M + m) / (M - m), Fraction(-2) / (M - m)]  # in variable u = B
    f = cheb_T(ell, s)
    f = pscale(f, 1 / peval(f, 0))
    one_minus = psub([Fraction(1)], f)
    assert one_minus[0] == 0
    g = one_minus[1:] if len(one_minus) > 1 else [Fraction(0)]
    P = pcompose(g, B)
    r = pcompose(f, B)
    assert psub([Fraction(1)], pmul(B, P)) == r
    return P, r

# ---------------------------------------------------------------- lattice search

SAMPLE_X = [Fraction(0), Fraction(1), Fraction(1, 2), Fraction(1, 4), Fraction(3, 4),
            Fraction(1, 8), Fraction(3, 8), Fraction(5, 8), Fraction(7, 8)]


def lattice_search_linear(B, Q, a_range, b_range, tol=Fraction(1, 10**30)):
    """Exhaustive certified search over P = (a + b x)/Q.

    Exact samples give lower bounds |r(x_s)| <= ||r||; candidates are certified in
    increasing order of this bound until it exceeds the best certified upper bound,
    which is a safe pruning rule.  Returns an enclosure of the lattice optimum.
    """
    B = ptrim(B)
    Bs = [peval(B, x) for x in SAMPLE_X]
    cands = []
    for a in a_range:
        for b in b_range:
            lb = max(abs(1 - Bv * (Fraction(a, Q) + Fraction(b, Q) * x)) for Bv, x in zip(Bs, SAMPLE_X))
            cands.append((lb, a, b))
    cands.sort()
    bestU, processed = inf, []
    for lb, a, b in cands:
        if lb >= bestU:
            break
        P = ptrim([Fraction(a, Q), Fraction(b, Q)])
        L, U = uniform_norm(psub([1], pmul(B, P)), tol)
        processed.append((L, U, P))
        bestU = min(bestU, U)
    lower = min([bestU] + [L for L, _, _ in processed])
    argmin = [P for L, U, P in processed if L <= bestU]
    return {"n_candidates": len(cands), "n_certified": len(processed),
            "best_value_lower": lower, "best_value_upper": bestU, "argmin": argmin}

# ---------------------------------------------------------------- LP minimax

def _basis_exact(basis, support):
    if basis == "monomial":
        return [[Fraction(0)] * j + [Fraction(1)] for j in support]
    if basis == "chebyshev":  # T_j(2x-1), support must be range(n)
        return [cheb_T(j, [Fraction(-1), Fraction(2)]) for j in support]
    raise ValueError(basis)


def _exact_solve(A, b):
    n = len(A)
    M = [list(row) + [bb] for row, bb in zip(A, b)]
    for c in range(n):
        piv = next((r for r in range(c, n) if M[r][c] != 0), None)
        if piv is None:
            return None
        M[c], M[piv] = M[piv], M[c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def dual_lower_bound(B, phis, points):
    """points: list of (x, s) with exact rational x in [0,1], s = +-1, len = len(phis)+1.

    If lambda >= 0 solves sum_i lam_i s_i B(x_i) phi_j(x_i) = 0 (all j), sum lam_i = 1,
    then for every P in span(phi): sum lam_i s_i r(x_i) = sum lam_i s_i <= ||1-BP||.
    Returns the exact lower bound (or None if no valid certificate)."""
    n = len(phis)
    if len(points) != n + 1:
        return None
    A = [[s * peval(B, x) * peval(ph, x) for x, s in points] for ph in phis]
    A.append([Fraction(1)] * (n + 1))
    lam = _exact_solve(A, [Fraction(0)] * n + [Fraction(1)])
    if lam is None or any(l < 0 for l in lam):
        return None
    lb = sum(l * s for l, (x, s) in zip(lam, points))
    return lb if lb > 0 else None


def lp_minimax(B, support, basis="monomial", n_init=200, iters=40, denom=10**14,
               tol=Fraction(1, 10**40), refine=True):
    """min_P max_[0,1] |1 - B P| over P in span{phi_j}; certified [lower, upper]."""
    from scipy.optimize import linprog
    B = ptrim(B)
    phis = _basis_exact(basis, support)
    Bf = np.polynomial.Polynomial([float(c) for c in B])
    phif = [np.polynomial.Polynomial([float(c) for c in ph]) for ph in phis]
    n = len(phis)
    X = list(0.5 - 0.5 * np.cos(np.pi * np.arange(n_init + 1) / n_init))
    fine = np.unique(np.concatenate([np.linspace(0, 1, 20001), 0.5 - 0.5 * np.cos(np.pi * np.arange(4001) / 4000)]))
    for _ in range(iters):
        Xa = np.array(X)
        G = np.stack([Bf(Xa) * f(Xa) for f in phif], axis=1)
        A_ub = np.vstack([np.hstack([-G, -np.ones((len(Xa), 1))]), np.hstack([G, -np.ones((len(Xa), 1))])])
        b_ub = np.concatenate([-np.ones(len(Xa)), np.ones(len(Xa))])
        c = np.zeros(n + 1); c[-1] = 1
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * n + [(0, None)], method="highs")
        p, qlp = res.x[:n], res.x[-1]
        rf = 1 - Bf(fine) * sum(pj * f(fine) for pj, f in zip(p, phif))
        ar = np.abs(rf)
        if ar.max() <= qlp * (1 + 1e-12) + 1e-300:
            break
        idx = [i for i in range(len(fine)) if (i == 0 or ar[i] >= ar[i - 1]) and (i == len(fine) - 1 or ar[i] >= ar[i + 1])]
        X.extend(float(fine[i]) for i in idx if ar[i] > qlp)
    # multiprecision Remez polish (dense / Haar supports)
    pq = None
    mref = None
    if refine:
        try:
            rf = 1 - Bf(fine) * sum(pj * f(fine) for pj, f in zip(p, phif))
            ar = np.abs(rf)
            ext = [i for i in range(len(fine)) if (i == 0 or ar[i] >= ar[i - 1]) and (i == len(fine) - 1 or ar[i] >= ar[i + 1])]
            ext = sorted(sorted(ext, key=lambda i: -ar[i])[: n + 1])
            if len(ext) == n + 1:
                pm, mref = remez(B, phis, [fine[i] for i in ext])
                pq = [Fraction(mpmath.nstr(c, 50, min_fixed=-mpmath.inf, max_fixed=mpmath.inf)).limit_denominator(10**45) for c in pm]
        except Exception:
            pq = None
    # exact rational candidate and certified upper bound
    if pq is None:
        pq = [Fraction(float(x)).limit_denominator(denom) for x in p]
    P = [Fraction(0)]
    for pj, ph in zip(pq, phis):
        P = padd(P, pscale(ph, pj))
    r = psub([Fraction(1)], pmul(B, P))
    L, U = uniform_norm(r, max(tol, abs(peval(r, 0)) * Fraction(1, 10**30)))
    lower = None
    if mref is not None and len(mref) == n + 1:
        pts = [(Fraction(mpmath.nstr(x, 40, min_fixed=-mpmath.inf, max_fixed=mpmath.inf)).limit_denominator(10**35), 0) for x in mref]
        pts = [(min(max(x, Fraction(0)), Fraction(1)), 1 if peval(r, x) > 0 else -1) for x, _ in pts]
        lower = dual_lower_bound(B, phis, pts)
    if lower is None:
        lower = _extremal_certificate(B, phis, r, n)
    if lower is None:  # fall back to LP marginals
        marg = res.ineqlin.marginals
        order = np.argsort(-np.abs(marg))[: n + 1]
        pts = [(min(max(Fraction(float(X[i % len(X)])).limit_denominator(10**12), Fraction(0)), Fraction(1)),
                1 if i < len(X) else -1) for i in order]
        lower = dual_lower_bound(B, phis, pts)
    if refine and (lower is None or U - lower > U * Fraction(1, 10**10)):
        # fallback: Remez from Chebyshev extremal points (robust for high degree)
        try:
            x0 = [0.5 - 0.5 * np.cos(np.pi * i / n) for i in range(n + 1)]
            pm, mref = remez(B, phis, x0, iters=80)
            pq2 = [Fraction(mpmath.nstr(c, 50, min_fixed=-mpmath.inf, max_fixed=mpmath.inf)).limit_denominator(10**45) for c in pm]
            P2 = [Fraction(0)]
            for pj, ph in zip(pq2, phis):
                P2 = padd(P2, pscale(ph, pj))
            r2 = psub([Fraction(1)], pmul(B, P2))
            L2, U2 = uniform_norm(r2, max(tol, abs(peval(r2, 0)) * Fraction(1, 10**30)))
            pts = [min(max(Fraction(mpmath.nstr(x, 40, min_fixed=-mpmath.inf, max_fixed=mpmath.inf)).limit_denominator(10**35), Fraction(0)), Fraction(1)) for x in mref]
            low2 = dual_lower_bound(B, phis, [(x, 1 if peval(r2, x) > 0 else -1) for x in pts]) if len(pts) == n + 1 else None
            if U2 < U:
                P, r, L, U = P2, r2, L2, U2
            if low2 is not None and (lower is None or low2 > lower):
                lower = low2
        except Exception:
            pass
    return {"P": P, "r": r, "upper": U, "attained": L, "lower": lower if lower is not None else Fraction(0),
            "q_lp": float(qlp), "support": list(support), "basis": basis, "dual_ok": lower is not None}

def _extremal_certificate(B, phis, r, n, grid=200001):
    """Pick the n+1 largest local extrema of |r| (with their signs), polish them by
    golden-section search, rationalize, and solve for an exact dual certificate."""
    rf = np.polynomial.Polynomial([float(c) for c in r])
    xs = np.linspace(0, 1, grid)
    v = rf(xs); a = np.abs(v)
    idx = [i for i in range(grid) if (i == 0 or a[i] >= a[i - 1]) and (i == grid - 1 or a[i] >= a[i + 1])]
    idx = sorted(idx, key=lambda i: -a[i])
    # keep distinct extrema (merge plateaus)
    chosen = []
    for i in idx:
        if all(abs(i - j) > 2 for j in chosen):
            chosen.append(i)
        if len(chosen) == n + 1:
            break
    if len(chosen) < n + 1:
        return None
    pts = []
    h = 1.0 / (grid - 1)
    for i in sorted(chosen):
        lo, hi = max(0.0, xs[i] - h), min(1.0, xs[i] + h)
        f = lambda t: -abs(rf(t))
        for _ in range(60):
            m1, m2 = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
            if f(m1) < f(m2): hi = m2
            else: lo = m1
        x = (lo + hi) / 2 if 0 < i < grid - 1 else xs[i]
        xq = min(max(Fraction(float(x)).limit_denominator(10**15), Fraction(0)), Fraction(1))
        pts.append((xq, 1 if peval(r, xq) > 0 else -1))
    return dual_lower_bound(B, phis, pts)


def remez(B, phis, x0, iters=40, dps=60, grid=3000):
    """Remez exchange in multiprecision for min ||1 - B P||, P in span(phis) (Haar case).
    x0: n+1 initial reference points.  Returns (mp coefficients of P in phis, reference)."""
    n = len(phis)
    with mpmath.workdps(dps):
        tomp = lambda c: mpmath.mpf(c.numerator) / c.denominator
        BPhi = [[tomp(c) for c in pmul(B, ph)] for ph in phis]   # B*phi_j, ascending
        ev = lambda co, x: mpmath.polyval(co[::-1], x)
        ref = sorted(mpmath.mpf(float(x)) for x in x0)
        L = max(len(c) for c in BPhi)
        xs_f = np.linspace(0, 1, grid + 1)
        p = None
        for _ in range(iters):
            A = mpmath.matrix(n + 1, n + 1)
            for i, x in enumerate(ref):
                for j in range(n):
                    A[i, j] = ev(BPhi[j], x)
                A[i, n] = (-1) ** i
            sol = mpmath.lu_solve(A, mpmath.matrix([1] * (n + 1)))
            p = [sol[j] for j in range(n)]
            rc = [mpmath.mpf(0)] * L
            for pj, co in zip(p, BPhi):
                for i, c in enumerate(co):
                    rc[i] -= pj * c
            rc[0] += 1
            drc = [i * rc[i] for i in range(1, L)]
            d2rc = [i * drc[i] for i in range(1, len(drc))]
            # locate extrema with float sampling of the (scaled) residual, polish in mp
            E = abs(sol[n])
            rcf = np.polynomial.Polynomial([float(c / E) for c in rc])
            a = np.abs(rcf(xs_f))
            pts = [mpmath.mpf(0), mpmath.mpf(1)]
            for i in range(1, grid):
                if a[i] >= a[i - 1] and a[i] >= a[i + 1]:
                    x = mpmath.mpf(float(xs_f[i]))
                    for _ in range(60):
                        dx = ev(drc, x) / ev(d2rc, x)
                        x -= dx
                        if abs(dx) < mpmath.mpf(10) ** (-dps + 8):
                            break
                    if not (xs_f[i - 1] <= x <= xs_f[i + 1]):
                        x = mpmath.mpf(float(xs_f[i]))
                    pts.append(x)
            pts = sorted(set(pts))
            groups = []
            for x in pts:
                v = ev(rc, x)
                if groups and mpmath.sign(groups[-1][1]) == mpmath.sign(v):
                    if abs(v) > abs(groups[-1][1]):
                        groups[-1] = (x, v)
                else:
                    groups.append((x, v))
            while len(groups) > n + 1:
                if abs(groups[0][1]) < abs(groups[-1][1]):
                    groups.pop(0)
                else:
                    groups.pop()
            if len(groups) < n + 1:
                break
            Mx = max(abs(g[1]) for g in groups)
            ref = [g[0] for g in groups]
            if Mx - E <= E * mpmath.mpf(10) ** (-dps + 20):
                break
        return p, ref


# ---------------------------------------------------------------- Bernstein-Walsh

def walsh_rho(B, dps=60):
    """min over roots z of B of rho(z) = |w|, w = y + sqrt(y^2-1), y = 2z-1, |w| > 1."""
    with mpmath.workdps(dps):
        B = ptrim(B)
        coeffs = [mpmath.mpf(c.numerator) / c.denominator for c in reversed(B)]
        roots = mpmath.polyroots(coeffs, maxsteps=200, extraprec=200) if len(coeffs) > 2 else [-coeffs[1] / coeffs[0]]
        best = mpmath.inf
        for z in roots:
            y = 2 * mpmath.mpc(z) - 1
            w = y + mpmath.sqrt(y * y - 1)
            rho = max(abs(w), 1 / abs(w))
            best = min(best, rho)
        return best


def walsh_lower_bound(B, D, dps=60):
    """Rational number <= rho_*^{-D}: every residual of degree <= D has ||r|| >= this."""
    with mpmath.workdps(dps):
        v = walsh_rho(B, dps) ** (-D) * (1 - mpmath.mpf(10) ** (-dps + 10))
        return Fraction(str(mpmath.nstr(v, dps - 15, min_fixed=-mpmath.inf, max_fixed=mpmath.inf)))
