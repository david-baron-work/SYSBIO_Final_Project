"""OLIFT fitting by Algorithm 2 (revised text).

The atoms are the local minimizers of the distance to the dominant R-dimensional
subspace of the compressed feature-mode flattening; the feature factors are then
fitted by least squares. Notation follows the paper:

    N realizations a, p features j, M basis functions psi_m, R components s.
    Realization a is observed at ell_a times; Y_a: (p, ell_a), Phi_a: (ell_a, M).

relax_phi: the functions phi_s need only be pairwise non-collinear instead of
linearly independent, so R may exceed M. The hypothesis 2 <= R <= min(p, M) becomes
2 <= R <= min(p, R*), and Step 6 checks the condition of the theorem on recovered
representations directly: rank V = R (so k_V = R), no two c_s collinear, and
k_U + k_V + k_{Q_c C} >= 2R + 2. Since k_U <= min(N, R) and k_{Q_c C} <= min(M0, R),
a certificate is possible only if min(N, R) + min(M0, R) >= R + 2.
"""
import warnings
from itertools import combinations
from math import comb

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment


# --------------------------------------------------------------------- basis

class BSplineBasis:
    """B-spline basis of degree `degree` on [lo, hi] with the given interior knots.

    basis(t) -> (len(t), M) evaluation matrix; basis.gram -> (M, M) L2 Gram matrix.
    """

    def __init__(self, lo, hi, interior, degree=3):
        self.lo, self.hi, self.degree = float(lo), float(hi), degree
        self.knots = np.r_[[lo] * (degree + 1), np.sort(interior), [hi] * (degree + 1)]
        self.M = len(self.knots) - degree - 1
        self.gram = self._gram()

    def __call__(self, t):
        t = np.clip(np.asarray(t, float), self.lo, self.hi)
        return BSpline.design_matrix(t, self.knots, self.degree).toarray()

    def _gram(self):
        # Gauss-Legendre with degree+1 nodes is exact for products of two pieces.
        x, w = np.polynomial.legendre.leggauss(self.degree + 1)
        G = np.zeros((self.M, self.M))
        br = np.unique(self.knots)
        for l, r in zip(br[:-1], br[1:]):
            B = self((r - l) / 2 * x + (r + l) / 2)
            G += B.T @ (((r - l) / 2 * w)[:, None] * B)
        return G


class FunctionBasis:
    """Basis of given vectorized functions on [lo, hi], with the same interface as
    BSplineBasis; the L2 Gram matrix is computed by Gauss-Legendre quadrature."""

    def __init__(self, funcs, lo, hi, n_quad=400):
        self.funcs, self.lo, self.hi, self.M = list(funcs), float(lo), float(hi), len(funcs)
        x, w = np.polynomial.legendre.leggauss(n_quad)
        B = self((hi - lo) / 2 * x + (hi + lo) / 2)
        self.gram = B.T @ (((hi - lo) / 2 * w)[:, None] * B)

    def __call__(self, t):
        t = np.asarray(t, float)
        return np.column_stack([f(t) for f in self.funcs])


def legendre_basis(lo, hi, M):
    """Legendre polynomials P_0..P_{M-1} on [lo, hi]."""
    to = lambda t: (2 * t - lo - hi) / (hi - lo)
    return FunctionBasis([lambda t, m=m: np.polynomial.legendre.Legendre.basis(m)(to(t)) for m in range(M)],
                         lo, hi)


def fourier_basis(lo, hi, M):
    """1, cos(k pi s), sin(k pi s), ... with s = (t - lo)/(hi - lo): half-range, so no
    periodicity is imposed between the ends."""
    L = hi - lo
    funcs = [lambda t: np.ones_like(t)]
    k = 1
    while len(funcs) < M:
        funcs.append(lambda t, k=k: np.cos(k * np.pi * (t - lo) / L))
        if len(funcs) < M:
            funcs.append(lambda t, k=k: np.sin(k * np.pi * (t - lo) / L))
        k += 1
    return FunctionBasis(funcs, lo, hi)


def periodic_fourier_basis(lo, hi, M):
    """1, cos(2k pi s), sin(2k pi s), ... with s = (t - lo)/(hi - lo): full-range, so every function
    has period hi - lo (cyclic data such as a gait cycle; odd M gives whole harmonics)."""
    L = hi - lo
    funcs = [lambda t: np.ones_like(t)]
    k = 1
    while len(funcs) < M:
        funcs.append(lambda t, k=k: np.cos(2 * k * np.pi * (t - lo) / L))
        if len(funcs) < M:
            funcs.append(lambda t, k=k: np.sin(2 * k * np.pi * (t - lo) / L))
        k += 1
    return FunctionBasis(funcs, lo, hi)


def gamma_basis(lo, hi, taus):
    """Impulse responses ((t - lo)/tau) exp(1 - (t - lo)/tau): zero at lo, peak 1 at lo + tau."""
    return FunctionBasis([lambda t, s=s: ((t - lo) / s) * np.exp(1 - (t - lo) / s) for s in taus], lo, hi)


# ------------------------------------------------------------------- helpers

def numerical_rank(A, tol):
    """Number of singular values larger than tol times the largest."""
    s = np.linalg.svd(np.atleast_2d(A), compute_uv=False)
    return int(np.sum(s > tol * s[0])) if s.size and s[0] > 0 else 0


def kruskal_rank(A, tol, max_subsets=200_000):
    """Numerical Kruskal rank of the columns of A, with its margin.

    Returns (k, margin): k is the largest integer such that every k columns have
    numerical rank k (tolerance tol, columns normalized), and margin is the smallest
    s_min/s_max over those k-subsets. A level with more than max_subsets subsets is
    skipped, so k is then a lower bound.
    """
    nrm = np.linalg.norm(A, axis=0)
    if A.size == 0 or np.any(nrm == 0):
        return 0, 0.0
    A = A / nrm
    n = A.shape[1]
    for k in range(numerical_rank(A, tol), 0, -1):
        if comb(n, k) > max_subsets:
            continue
        worst = np.inf
        for S in combinations(range(n), k):
            s = np.linalg.svd(A[:, S], compute_uv=False)
            worst = min(worst, s[-1] / s[0])
            if s[-1] <= tol * s[0]:
                break
        else:
            return k, float(worst)
    return 0, 0.0


def certifiable_R_max(N, M0, R_cap):
    """Largest R in [2, R_cap] with min(N, R) + min(M0, R) >= R + 2 (0 if none)."""
    ok = [R for R in range(2, R_cap + 1) if min(N, R) + min(M0, R) >= R + 2]
    return max(ok) if ok else 0


def t_stat(u, v, groups=None):
    """Self-normalized statistic T(u, v); with groups, computed from group sums.

    groups: integer labels of length N (realizations sharing patient effects).
    """
    z = u * v
    if groups is not None:
        z = np.bincount(groups, weights=z)
    den = np.sqrt(np.sum(z ** 2))
    return float(np.sum(z) / den) if den > 0 else 0.0


def cosines(A):
    """Absolute cosines between the columns of A: (R, R)."""
    An = A / np.linalg.norm(A, axis=0)
    return np.abs(An.T @ An)


def match(true, est, inner=None):
    """Match the columns of est to those of true by maximal |cosine|.

    inner: (n, n) Gram matrix of the inner product (identity if None).
    Returns (perm, |cos| of matched pairs): est[:, perm[s]] matches true[:, s].
    """
    G = np.eye(true.shape[0]) if inner is None else inner
    nt = np.sqrt(np.einsum('is,ij,js->s', true, G, true))
    ne = np.sqrt(np.einsum('is,ij,js->s', est, G, est))
    C = np.abs(true.T @ G @ est) / np.outer(nt, ne)
    rows, cols = linear_sum_assignment(-C)
    return cols, C[rows, cols]


def predict(U, V, C, Phi_a, a):
    """Fitted block of realization a, (p, ell_a): sum_s u_s(a) v_s phi_s(t_ak)."""
    return (V * U[a]) @ (Phi_a @ C).T


# --------------------------------------------------------------- Algorithm 2

TOL_RULES = ('text', 'no_gamma', 'tau0')


def fit_olift(Y, Phi, R, gram, *, tau=1e-6, eps=1e-12, eta=0.5, z=np.inf,
              I_max=2000, B=5, J=None, groups=None, rng=None, force=False,
              tol_rules=('text',), relax_phi=False, symmetric_starts=True, near_orthogonality=True,
              min_map_angle=None, search='multistart', orthogonal=False):
    """Fit an OLIFT decomposition of length R (Steps 1-7).

    near_orthogonality=False drops every use of near-orthogonal u_s: no symmetric starts,
    no test (b) in the selection (z = inf), and no T statistics or u cosines in the report.
    What remains is the inexact-rank procedure of MCPCA: atoms are the rank-one elements
    closest to the dominant R-dimensional subspace, taken in increasing order of F, and
    the feature factors are fitted by least squares.

    Y: list of N arrays (p, ell_a). Phi: list of N arrays (ell_a, M).
    gram: (M, M) basis Gram matrix G_F. groups: optional labels of length N;
    realizations with the same label share patient effects (third remark).
    tau must leave tau**2 well above machine precision (the updates use G(u)).
    force: proceed when R > R* (the generic theorems no longer apply).
    tol_rules: selection tolerances applied to the same pool of candidates. The first
        gives the top-level result; all are reported under out['by_rule'].
          'text'      tau_sel = max(tau0, sqrt(2F)), tau0 = max(tau, 100 sqrt(eps), gamma)
          'no_gamma'  the same without gamma in tau0
          'tau0'      tau_sel = tau0 = max(tau, 100 sqrt(eps))
    relax_phi: allow linearly dependent phi_s (see the module docstring).
    symmetric_starts: use the starts built on near-orthogonal u_s. Turn off, together
        with z = inf, when the u_s are designed rather than random draws.
    min_map_angle: degrees; a further selection test (c): a candidate is rejected if, with
        it added, two least-squares maps v_s of the list are closer than this angle.
    search: 'multistart' (the text: J starts on the top-R subspace, then selection, which can
        return fewer than R atoms) or 'deflation' (as MCPCA/MSPM: R steps; step s runs J starts
        on the top-(R - s + 1) subspace of the current residual, takes the lowest-F atom whose
        map passes test (c) (the lowest-F atom if none does, flagged), and subtracts that atom
        with its least-squares map). Deflation always returns R atoms. MCPCA can deflate
        exactly because its covariance tensor is symmetric; this flattening is not, so the
        least-squares deflation is exact only for orthogonal atoms. The maps are then refitted
        jointly (Step 5); als_refine can refine all factors.
    orthogonal: orthonormal maps v_s. Step 5 then refines the least-squares factors by alternating
        least squares with V constrained to orthonormal columns (als_refine with orthogonal=True:
        each V-step is the orthogonal Procrustes solution), and Steps 6-7 describe the refined
        factors (k_V = R, maps 90 degrees apart). The atom search (Step 4) is unchanged.
    Returns a dict: factors U (N, R), V (p, R), C (M, R) and the Step 7 report.
    """
    rng = np.random.default_rng(rng)
    N, p, M = len(Y), Y[0].shape[0], Phi[0].shape[1]
    J = J if J is not None else 10 * R
    if not near_orthogonality:
        symmetric_starts, z = False, np.inf
    if groups is not None:
        groups = np.unique(np.asarray(groups), return_inverse=True)[1]
    unknown = set(tol_rules) - set(TOL_RULES)
    if unknown:
        raise ValueError(f'unknown selection rules {unknown}')

    # Step 1: assess the schedules. Realizations with the same schedule share one SVD.
    cache, Ls, Ws, sig_a, Ks = {}, [], [], [], []
    for P in Phi:
        key = (P.shape, P.tobytes())
        if key not in cache:
            Ua, s, Vt = np.linalg.svd(P, full_matrices=True)
            ka = int(np.sum(s > tau * s[0])) if s.size and s[0] > 0 else 0
            cache[key] = (Ua[:, :ka], s[:ka], Vt[:ka].T, Vt[ka:].T)
        La, sa, Wa, Ka = cache[key]
        Ls.append(La); sig_a.append(sa); Ws.append(Wa); Ks.append(Ka)
    k = np.array([len(s) for s in sig_a])
    Pt = [s[:, None] * W.T for s, W in zip(sig_a, Ws)]          # (k_a, M)
    G = np.stack([P.T @ P for P in Pt])                          # (N, M, M)
    K = int(k.sum())
    R_star = int(np.sum(k - 1) - (M - 1))
    R_cap = p if relax_phi else min(p, M)
    if not (M >= 2 and k.min() >= 1 and 2 <= R <= R_cap):
        raise ValueError(f'need M>=2, k_a>=1, 2<=R<={"p" if relax_phi else "min(p,M)"}: '
                         f'M={M}, min k_a={k.min()}, p={p}, R={R}')
    if R > R_star:
        msg = f'R={R} exceeds the rank budget R*={R_star}'
        if not force:
            raise ValueError(msg)
        warnings.warn(msg)
    Kall = np.hstack(Ks)
    if Kall.shape[1] == 0:
        Qc = np.eye(M)
    else:
        Uk, sk, _ = np.linalg.svd(Kall, full_matrices=True)
        Qc = Uk[:, numerical_rank(Kall, tau):].T                 # (M0, M)
    M0 = Qc.shape[0]

    # Step 2: test stitching.
    if k.max() == M:
        r_max = M - 1
        stitching = 'holds: a schedule is unisolvent'
    else:
        r_max = 0
        for _ in range(B):
            c = rng.standard_normal(M)
            blocks = []
            for P in Pt:
                zh = P @ c
                zh /= np.linalg.norm(zh)
                blocks.append(P - np.outer(zh, zh @ P))
            r_max = max(r_max, numerical_rank(np.vstack(blocks), tau))
        if r_max < M - 1:
            raise ValueError(f'stitching test failed: r_max={r_max} < M-1={M - 1}')
        stitching = ('supported' if r_max == M - 1
                     else 'r_max = M conflicts with the rank bound; check tau')

    # Step 3: compress the data and calculate the subspace.
    Yt = np.hstack([Ya @ La for Ya, La in zip(Y, Ls)])          # (p, K)
    rho0_sq = float(sum(np.sum(Ya ** 2) for Ya in Y) - np.sum(Yt ** 2))
    _, sig, Vt = np.linalg.svd(Yt, full_matrices=False)
    if len(sig) < R or sig[R - 1] <= tau * sig[0]:
        raise ValueError('the compressed data have numerical rank below R')
    Q = Vt[:R].T                                                 # (K, R)
    gamma = float(sig[R] / sig[R - 1]) if len(sig) > R else 0.0
    rhoR_sq = float(np.sum(Yt ** 2) - np.sum(sig[:R] ** 2))
    off = np.r_[0, np.cumsum(k)]
    Qa = [Q[off[a]:off[a + 1]] for a in range(N)]
    Theta = np.stack([Qa[a].T @ Pt[a] for a in range(N)])        # (N, R, M)

    # Step 4: find the atoms closest to the subspace.
    def F_value(u, c):
        num = np.sum((np.einsum('a,arm->rm', u, Theta) @ c) ** 2)
        den = c @ np.einsum('a,amn->mn', u ** 2, G) @ c
        return 1.0 - num / den if den > 0 else np.nan

    def G_plus(u):
        lam, Wd = eigh(np.einsum('a,amn->mn', u ** 2, G))
        if lam[-1] <= 0:
            return None
        keep = lam > tau ** 2 * lam[-1]
        return (Wd[:, keep] / lam[keep]) @ Wd[:, keep].T

    def update_u(c):
        g = Theta @ c                                            # (N, R)
        n = np.einsum('m,amn,n->a', c, G, c)
        if n.max() <= 0:
            return None
        act = n > tau ** 2 * n.max()
        _, Vg = eigh((g[act].T / n[act]) @ g[act])
        u = np.zeros(N)
        u[act] = g[act] @ Vg[:, -1] / n[act]
        nu = np.linalg.norm(u)
        return u / nu if nu > 0 else None

    def update_c(u):
        Gp = G_plus(u)
        if Gp is None:
            return None, np.nan
        Th = np.einsum('a,arm->rm', u, Theta)
        lam, Vy = eigh(Th @ Gp @ Th.T)
        c = Gp @ Th.T @ Vy[:, -1]
        nc = np.linalg.norm(c)
        return (c / nc if nc > 0 else None), max(0.0, 1.0 - lam[-1])

    def run(u, c):
        u, c = u / np.linalg.norm(u), c / np.linalg.norm(c)
        F_prev = F_value(u, c)
        for i in range(1, I_max + 1):
            u = update_u(c)
            if u is None:
                return None
            c, F = update_c(u)
            if c is None:
                return None
            if abs(F - F_prev) < eps:
                return u, c, F, True
            F_prev = F
        return u, c, F, False

    # Algebraic and symmetric starts.
    X = np.stack([Qc @ (Ws[a] / sig_a[a]) @ Qa[a] for a in range(N)])   # (N, M0, R)

    def pairs_from(Wm):
        out = []
        for s in range(Wm.shape[1]):
            w = Wm[:, s]
            _, _, vt = np.linalg.svd(np.einsum('amr,r->ma', X, w))
            u = vt[0]
            Gp = G_plus(u)
            if Gp is None:
                continue
            c = Gp @ np.einsum('a,arm->rm', u, Theta).T @ w
            if np.linalg.norm(c) > 0:
                out.append((u, c))
        return out

    starts = []
    Xi = None
    if M0 >= R:
        x, y = rng.standard_normal((2, N))
        Xi = np.linalg.pinv(np.einsum('a,amr->mr', y, X), rcond=tau) @ np.einsum('a,amr->mr', x, X)
    elif 2 <= M0 < R and N >= R:
        x, y = rng.standard_normal((2, M0))
        Xi = np.linalg.pinv(np.einsum('amr,m->ar', X, y), rcond=tau) @ np.einsum('amr,m->ar', X, x)
    n_alg = 0
    if Xi is not None and np.all(np.isfinite(Xi)):
        ev, Wm = np.linalg.eig(Xi)
        real = np.max(np.abs(ev.imag)) <= 1e-8 * max(np.max(np.abs(ev)), 1e-300)
        if real and np.linalg.cond(Wm) < 1 / tau:
            starts += [(u, c, 'algebraic') for u, c in pairs_from(Wm.real)]
            n_alg = len(starts)
    if symmetric_starts and M0 >= 2:
        S1 = np.einsum('amr,amq->rq', X, X)
        Gr = rng.standard_normal((M0, M0))
        S2 = np.einsum('amr,mn,anq->rq', X, (Gr + Gr.T) / 2, X)
        l1 = np.linalg.eigvalsh(S1)
        if l1[-1] > 0 and l1[0] > tau * l1[-1]:
            starts += [(u, c, 'symmetric') for u, c in pairs_from(eigh(S2, S1)[1])]
    n_sym = len(starts) - n_alg

    # Selection rules: (tau0, tau_sel as a function of F).
    t_base = max(tau, 100 * np.sqrt(eps))
    rules = {}
    for r in tol_rules:
        t0 = max(t_base, gamma) if r == 'text' else t_base
        rules[r] = (t0, (lambda F, t0=t0: t0) if r == 'tau0'
                    else (lambda F, t0=t0: max(t0, np.sqrt(2 * F))))

    def atoms(U, C):
        return np.column_stack([np.concatenate([U[a, s] * (Pt[a] @ C[:, s]) for a in range(N)])
                                for s in range(U.shape[1])])

    cos_floor = np.cos(np.deg2rad(min_map_angle)) if min_map_angle is not None else None

    def maps_apart(cands):
        # Test (c): least-squares maps of these atoms are at least min_map_angle apart.
        At = atoms(np.column_stack([d['u'] for d in cands]), np.column_stack([d['c'] for d in cands]))
        Vc = np.linalg.lstsq(At, Yt.T, rcond=None)[0].T
        return np.max(cosines(Vc) - np.eye(len(cands))) <= cos_floor

    def select(cands, tsel):
        chosen = []
        for cd in sorted(cands, key=lambda d: d['F']):
            Wm = np.column_stack([d['w'] for d in chosen] + [cd['w']])
            if numerical_rank(Wm, tsel(cd['F'])) < Wm.shape[1]:
                continue
            if any(abs(t_stat(cd['u'], d['u'], groups)) > z for d in chosen):
                continue
            if cos_floor is not None and chosen and not maps_apart(chosen + [cd]):
                continue
            chosen.append(cd)
            if len(chosen) == R:
                break
        return chosen

    def done():
        # Every rule selects R candidates with F <= tau0^2. The selection takes the
        # candidates in increasing order of F, so only those with F <= tau0^2 matter.
        for t0, tsel in rules.values():
            small = [d for d in retained if d['F'] <= t0 ** 2]
            if len(small) < R or len(select(small, tsel)) < R:
                return False
        return True

    F_stop = max(t0 for t0, _ in rules.values()) ** 2
    retained, n_imax, n_failed, h_used = [], 0, 0, 0
    deflation_log = []
    if search == 'multistart':
        for h in range(J):
            h_used = h + 1
            if h < len(starts):
                u0, c0, kind = starts[h]
            else:
                u0, c0, kind = rng.standard_normal(N), rng.standard_normal(M), 'random'
            res = run(u0, c0)
            if res is None:
                n_failed += 1
                continue
            u, c, F, converged = res
            if not converged:
                n_imax += 1
                continue
            if F > eta:
                continue
            th = np.einsum('a,arm->rm', u, Theta) @ c
            retained.append(dict(u=u, c=c, F=F, w=th / np.linalg.norm(th), start=kind))
            if F <= F_stop and done():
                break
    elif search == 'deflation':
        Theta_full, Yres = Theta, Yt.copy()
        for s_ in range(R):
            _, _, Vr = np.linalg.svd(Yres, full_matrices=False)
            Qs = Vr[:R - s_].T
            Theta = np.stack([Qs[off[a]:off[a + 1]].T @ Pt[a] for a in range(N)])   # the updates read Theta
            cands = []
            for h in range(J):
                h_used += 1
                res = run(rng.standard_normal(N), rng.standard_normal(M))
                if res is None:
                    n_failed += 1
                    continue
                u, c, F, converged = res
                if not converged:
                    n_imax += 1
                    continue
                cands.append(dict(u=u, c=c, F_step=F))
            Theta = Theta_full
            if not cands:
                break
            cands.sort(key=lambda d_: d_['F_step'])
            pick = next((cd for cd in cands if cos_floor is None or not retained or maps_apart(retained + [cd])), None)
            angle_ok = pick is not None
            pick = pick if angle_ok else cands[0]
            alpha = atoms(pick['u'][:, None], pick['c'][:, None])[:, 0]
            Yres = Yres - np.outer(Yres @ alpha / (alpha @ alpha), alpha)
            th = np.einsum('a,arm->rm', pick['u'], Theta) @ pick['c']
            pick.update(F=F_value(pick['u'], pick['c']), w=th / np.linalg.norm(th), start='deflation')
            retained.append(pick)
            deflation_log.append(dict(step=s_ + 1, subspace_dim=R - s_, F_step=pick['F_step'], F_full=pick['F'],
                                      angle_test_passed=angle_ok, n_candidates=len(cands)))
    else:
        raise ValueError(f'unknown search {search}')

    # Steps 5-7 for one selection.
    def pairs_rank_two(A):
        return all(numerical_rank(A[:, [i, j]], tau) == 2
                   for i in range(R) for j in range(i + 1, R))

    def finish(sel):
        if len(sel) < R:
            return dict(complete=False)
        # Step 5: recover the factors.
        U = np.column_stack([d['u'] for d in sel])
        C = np.column_stack([d['c'] for d in sel])
        At = atoms(U, C)
        V = np.linalg.lstsq(At, Yt.T, rcond=None)[0].T            # Ytil (At^+)^T
        r = np.linalg.norm(V, axis=0)
        q = np.sqrt(np.einsum('ms,mn,ns->s', C, gram, C))
        if np.any(r == 0) or np.any(q == 0):
            return dict(complete=False, invalid='zero r_s or q_s')
        V, C, U = V / r, C / q, U * (r * q)
        orth = None
        if orthogonal:
            ref = als_refine(Y, Phi, U, V, C, gram, orthogonal=True)
            U, V, C = ref['U'], ref['V'], ref['C']
            orth = dict(n_iter=ref['n_iter'], converged=ref['converged'])
        At = atoms(U, C)
        resid = np.sqrt(max(rho0_sq, 0) + np.sum((Yt - V @ At.T) ** 2))

        # Step 6: check identifiability (of the fitted quasi-tensor).
        QC = Qc @ C
        kU, mU = kruskal_rank(U, tau)
        kV, mV = kruskal_rank(V, tau)
        kW, mW = kruskal_rank(QC, tau) if M0 else (0, 0.0)
        kC = kruskal_rank(C, tau)[0]
        rank_V, rank_C = numerical_rank(V, tau), numerical_rank(C, tau)
        ranks = rank_V == R and (kC >= 2 if relax_phi else rank_C == R)
        nonzero_u = bool(np.all(np.abs(U) > tau * np.max(np.abs(U), axis=0)))
        kruskal = kU + kV + kW >= 2 * R + 2
        Un = U / np.linalg.norm(U, axis=0)
        nQC = np.linalg.norm(QC, axis=0)
        alt_i = numerical_rank(QC, tau) == R and pairs_rank_two(Un)
        alt_ii = (numerical_rank(Un, tau) == R and bool(np.all(nQC > 0))
                  and pairs_rank_two(QC / np.where(nQC > 0, nQC, 1)))
        Wsel = np.column_stack([d['w'] for d in sel])

        # Step 7: report.
        T = (np.array([[t_stat(U[:, s], U[:, t], groups) if s != t else np.nan
                        for t in range(R)] for s in range(R)]) if near_orthogonality else None)
        return dict(complete=True, U=U, V=V, C=C, F=np.array([d['F'] for d in sel]),
                    start_kind=[d['start'] for d in sel], residual=resid,
                    lower_bound=np.sqrt(max(rho0_sq, 0) + max(rhoR_sq, 0)),
                    rank_V=rank_V, rank_C=rank_C,
                    kruskal=dict(k_U=kU, k_V=kV, k_QcC=kW, k_C=kC, margin_U=mU, margin_V=mV,
                                 margin_QcC=mW, needed=2 * R + 2),
                    checks=dict(ranks=bool(ranks), nonzero_u=nonzero_u, kruskal=bool(kruskal),
                                alt_i=bool(alt_i), alt_ii=bool(alt_ii)),
                    identifiable=bool(ranks and nonzero_u and (kruskal if relax_phi else (alt_i or alt_ii))),
                    max_cos_w=float(np.max(cosines(Wsel) - np.eye(R))),
                    min_map_angle_deg=float(np.degrees(np.arccos(min(1.0, np.max(cosines(V) - np.eye(R)))))),
                    cos_U=cosines(U) if near_orthogonality else None, T=T, orthogonal=orth)

    out = dict(k=k, K=K, R_star=R_star, M0=M0, R_cert_max=certifiable_R_max(N, M0, min(R_cap, R_star)),
               r_max=r_max, stitching=stitching, sigma=sig, gamma=gamma,
               rho0=np.sqrt(max(rho0_sq, 0)), rhoR=np.sqrt(max(rhoR_sq, 0)),
               data_norm=np.sqrt(max(rho0_sq, 0) + np.sum(Yt ** 2)),
               n_starts=dict(algebraic=n_alg, symmetric=n_sym), J_used=h_used,
               n_retained=len(retained), n_imax=n_imax, n_failed=n_failed,
               retained=dict(F=np.array([d['F'] for d in retained]),
                             W=np.array([d['w'] for d in retained]).T.reshape(R, -1),
                             U=np.array([d['u'] for d in retained]).T.reshape(N, -1),
                             C=np.array([d['c'] for d in retained]).T.reshape(M, -1),
                             start=[d['start'] for d in retained]))
    by_rule = {}
    if search == 'deflation':
        by_rule['deflation'] = dict(tau0=None, n_selected=len(retained), **finish(retained))
        out['deflation'] = deflation_log
    else:
        for r, (t0, tsel) in rules.items():
            sel = select(retained, tsel)
            by_rule[r] = dict(tau0=t0, n_selected=len(sel), **finish(sel))
    out.update(by_rule[next(iter(by_rule))])
    out['by_rule'] = by_rule
    return out


# ------------------------------------------------- collinear functions (one phi)

def fit_shared_phi(Y, Phi, R, gram, *, n_starts=10, iters=5000, tol=1e-12, rng=None):
    """Length-R fit in which all components share one function (phi_s collinear).

    Model: Y_a ~ w_a (Phi_a c)^T with W = [w_1 ... w_N] = V U^T of rank R, so each
    realization's block is rank one. Alternating least squares: for fixed c the best W
    is a weighted rank-R truncation (weights ||Phi_a c||), for fixed W the best c solves
    a linear system. Only W and c are determined: (U, V) -> (U A^-T, V A) fits equally
    well for any invertible A, so the components are not identifiable (k_C = 1).
    Returns dict(W (p, N), c (M,), V (p, R) orthonormal, U (N, R) = W^T V, residual,
    data_norm, n_iter) for the best of n_starts random starts.
    """
    rng = np.random.default_rng(rng)
    N, M = len(Y), Phi[0].shape[1]
    PtP = [P.T @ P for P in Phi]
    data_sq = sum(np.sum(Ya ** 2) for Ya in Y)
    best = None
    for _ in range(n_starts):
        c = rng.standard_normal(M)
        prev = np.inf
        for it in range(1, iters + 1):
            g = [P @ c for P in Phi]
            n = np.array([gi @ gi for gi in g])
            sq = np.sqrt(n)
            Wh = np.column_stack([Y[a] @ g[a] / n[a] for a in range(N)])
            Uz, sz, Vz = np.linalg.svd(Wh * sq, full_matrices=False)
            W = ((Uz[:, :R] * sz[:R]) @ Vz[:R]) / sq
            H = sum((W[:, a] @ W[:, a]) * PtP[a] for a in range(N))
            b = sum(Phi[a].T @ (Y[a].T @ W[:, a]) for a in range(N))
            c = np.linalg.lstsq(H, b, rcond=None)[0]
            q = np.sqrt(c @ gram @ c)
            c, W = c / q, W * q
            obj = sum(np.sum((Y[a] - np.outer(W[:, a], Phi[a] @ c)) ** 2) for a in range(N))
            if prev - obj < tol * prev:
                break
            prev = obj
        if best is None or obj < best[0]:
            best = (obj, W, c, it)
    obj, W, c, it = best
    Vw, sw, Uw = np.linalg.svd(W, full_matrices=False)
    return dict(W=W, c=c, V=Vw[:, :R], U=(Uw[:R].T * sw[:R]), residual=np.sqrt(obj),
                data_norm=np.sqrt(data_sq), n_iter=it)


# ------------------------------------------------------- least-squares refinement

def als_refine(Y, Phi, U, V, C, gram, *, iters=3000, tol=1e-10, min_map_angle=None, orthogonal=False):
    """Least-squares refinement of an OLIFT fit by alternating least squares.

    Minimizes sum_a ||Y_a - V diag(u_a) (Phi_a C)^T||_F^2 over U (N, R), V (p, R) and
    C (M, R), starting from the given factors (the OLIFT output). Each step solves one factor
    exactly given the other two. If min_map_angle (degrees) is set, after every V-step any
    two maps closer than that angle are rotated apart, symmetrically in their plane, to
    exactly that angle; this is a projection, so the objective can rise at that step.
    If orthogonal, V is constrained to orthonormal columns. The V-step is then the orthogonal
    Procrustes solution, V = polar factor of sum_a Y_a B_a with B_a = Phi_a C diag(u_a); it is
    exact because ||V B_a^T|| does not depend on an orthonormal V. min_map_angle is then moot.
    When all Phi_a are one object (a common schedule), the steps run on stacked arrays.
    After every sweep ||v_s|| = 1 and ||phi_s||_L2 = 1, the scale going to u_s.
    Returns dict(U, V, C, explained, n_iter, converged, angle_active (at the last sweep),
    min_map_angle_deg, congruence (R, R) signed product of the cosines of the three factors).
    """
    N, R = U.shape
    M = C.shape[0]
    U, V, C = U.astype(float).copy(), V.astype(float).copy(), C.astype(float).copy()
    common = all(P is Phi[0] for P in Phi)
    if common:
        Ys, P0 = np.stack(Y), Phi[0]                                         # (N, p, ell)
        PtP0 = P0.T @ P0
    else:
        PtP = [P.T @ P for P in Phi]
    data_sq = sum(np.sum(y ** 2) for y in Y)
    cfloor = np.cos(np.deg2rad(min_map_angle)) if min_map_angle is not None and not orthogonal else None

    def objective():
        if common:
            return float(np.sum((Ys - np.einsum('ps,as,ls->apl', V, U, P0 @ C, optimize=True)) ** 2))
        return sum(np.sum((Y[a] - (V * U[a]) @ (Phi[a] @ C).T) ** 2) for a in range(N))

    def push_apart(V):
        active = False
        for _ in range(20):
            Vn = V / np.linalg.norm(V, axis=0)
            Gm = Vn.T @ Vn
            np.fill_diagonal(Gm, 0)
            i, j = np.unravel_index(np.argmax(np.abs(Gm)), Gm.shape)
            if abs(Gm[i, j]) <= cfloor + 1e-12:
                break
            active = True
            sg = np.sign(Gm[i, j])
            a_, b_ = Vn[:, i], sg * Vn[:, j]
            m = (a_ + b_) / np.linalg.norm(a_ + b_)
            dv = (a_ - b_) / np.linalg.norm(a_ - b_)
            h = np.deg2rad(min_map_angle) / 2
            ni, nj = np.linalg.norm(V[:, i]), np.linalg.norm(V[:, j])
            V[:, i] = ni * (np.cos(h) * m + np.sin(h) * dv)
            V[:, j] = nj * sg * (np.cos(h) * m - np.sin(h) * dv)
        return V, active

    prev, active, converged, it = objective(), False, False, 0
    for it in range(1, iters + 1):
        if common:
            H = P0 @ C
            S, BtB = np.einsum('apl,ls,as->ps', Ys, H, U, optimize=True), (H.T @ H) * (U.T @ U)
        else:
            B = [(Phi[a] @ C) * U[a] for a in range(N)]                      # ell_a x R
            S, BtB = sum(Y[a] @ B[a] for a in range(N)), sum(b.T @ b for b in B)
        if orthogonal:
            Pm, _, Qt = np.linalg.svd(S, full_matrices=False)
            V = Pm @ Qt
        else:
            V = np.linalg.lstsq(BtB, S.T, rcond=None)[0].T
            if cfloor is not None:
                V, active = push_apart(V)
        VtV = V.T @ V
        if common:
            U = np.linalg.lstsq(VtV * (H.T @ H), np.einsum('js,ajk,ks->as', V, Ys, H, optimize=True).T, rcond=None)[0].T
        else:
            for a in range(N):
                Ha = Phi[a] @ C
                U[a] = np.linalg.lstsq(VtV * (Ha.T @ Ha), np.einsum('js,jk,ks->s', V, Y[a], Ha), rcond=None)[0]
        VtV = V.T @ V
        if common:
            lhs = np.kron((U.T @ U) * VtV, PtP0)
            rhs = P0.T @ np.einsum('apl,ps,as->ls', Ys, V, U, optimize=True)
        else:
            lhs = sum(np.kron(np.outer(U[a], U[a]) * VtV, PtP[a]) for a in range(N))
            rhs = sum(Phi[a].T @ Y[a].T @ (V * U[a]) for a in range(N))
        C = np.linalg.lstsq(lhs, rhs.reshape(-1, order='F'), rcond=None)[0].reshape(M, R, order='F')
        r = np.linalg.norm(V, axis=0)
        q = np.sqrt(np.einsum('ms,mn,ns->s', C, gram, C))
        V, C, U = V / r, C / q, U * (r * q)
        obj = objective()
        if abs(prev - obj) < tol * prev:
            converged = True
            break
        prev = obj
    cosC = np.einsum('ms,mn,nt->st', C, gram, C)
    congruence = (U.T @ U / np.outer(np.linalg.norm(U, axis=0), np.linalg.norm(U, axis=0))) * (V.T @ V) * cosC
    return dict(U=U, V=V, C=C, explained=float(1 - obj / data_sq), n_iter=it, converged=converged,
                angle_active=bool(active),
                min_map_angle_deg=float(np.degrees(np.arccos(min(1.0, np.max(cosines(V) - np.eye(R)))))) if R > 1 else 90.0,
                congruence=congruence, weights_rel=np.linalg.norm(U, axis=0) / np.sqrt(data_sq))
