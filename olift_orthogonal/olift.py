"""OLIFT with orthonormal maps: an MCPCA-style deflation search, then least squares with V^T V = I.

Model, for N realizations a, realization a observed at ell_a times t_ak:

    Y_a(j, k) ~ sum_s u_s(a) v_s(j) phi_s(t_ak),   phi_s = sum_m c_s(m) psi_m,   s = 1, ..., R,
    with the maps orthonormal: V^T V = I.

Notation follows the paper: p features j, M basis functions psi_m, R components s; Y_a is (p, ell_a) and
Phi_a = [psi_m(t_ak)] is (ell_a, M); U is (N, R), V (p, R), C (M, R).

The settings are R, J, I_max, eps, tau, the seed rng, and the refinement's iters and tol. There are no others:
no multistart selection, no near-orthogonality (symmetric starts, T test), no map-angle test, no eta filter.
See PROTOCOL.md for the steps.
"""
from itertools import combinations
from math import comb

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment

STITCH_TRIALS = 5                       # repetitions of the randomized stitching test (Step 2)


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


# ------------------------------------------------------------------ the fit

def fit_olift(Y, Phi, R, gram, *, J=200, I_max=5000, eps=1e-12, tau=1e-6, rng=0, iters=3000, tol=1e-10):
    """Fit OLIFT with orthonormal maps (Steps 1-7 of PROTOCOL.md).

    Y: list of N arrays (p, ell_a). Phi: list of N arrays (ell_a, M). gram: (M, M) L2 Gram matrix of the basis.
    R: number of components, 2 <= R <= min(p, M).
    J: random starts per deflation step. I_max: largest number of sweeps of one start.
    eps: a start has converged when F changes by less than eps in a sweep.
    tau: rank and pseudo-inverse cutoff, relative to the largest singular value or eigenvalue; tau**2 must stay
        well above machine precision (the updates use G(u)).
    rng: seed (or Generator) of the random starts; the default 0 makes a refit reproduce the factors exactly.
    iters, tol: the refinement (Step 5) stops after iters sweeps, or when the objective changes by less than
        tol of itself.

    Step 4 is a deflation, as in MCPCA. Step s searches the top (R - s + 1)-dimensional row space of the residual
    for the rank-one atom alpha(u, c) closest to it (lowest F over J random starts), takes the map v_s whose
    projection of the residual is that atom, v_s ~ (Y_res^T)^+ alpha on that subspace, and removes v_s from the
    residual's feature space: Y_res <- (I - v_s v_s^T) Y_res. With orthonormal maps this removes exactly the
    component found, so every later step searches a subspace spanned by the remaining atoms, and the maps come
    out orthonormal. Step 5 refines all factors by least squares with V^T V = I (refine).

    Returns a dict: factors U (N, R), V (p, R) with V^T V = I, C (M, R), with ||v_s|| = 1, ||phi_s||_L2 = 1, the
    largest |phi_s| over the observed times positive and the largest weight of v_s positive (u_s takes the scale
    and the signs); the deflation log; the residual and the explained energy, after the deflation and after the
    refinement; and the identifiability checks of Step 6.
    """
    rng = np.random.default_rng(rng)
    N, p, M = len(Y), Y[0].shape[0], Phi[0].shape[1]

    # Step 1: assess the schedules. Realizations with the same schedule share one SVD, one compressed basis
    # Pt_a = Sigma_a W_a^T and one Gram matrix G_a = Pt_a^T Pt_a: G holds one per distinct schedule, gi[a] is a's.
    cache, Ls, Ws, sig_a, Ks, Pt, gi, G = {}, [], [], [], [], [], [], []
    for P in Phi:
        key = (P.shape, P.tobytes())
        if key not in cache:
            La, s, Vt = np.linalg.svd(P, full_matrices=True)
            ka = int(np.sum(s > tau * s[0])) if s.size and s[0] > 0 else 0
            Pta = s[:ka, None] * Vt[:ka]                                         # (k_a, M)
            cache[key] = (La[:, :ka], s[:ka], Vt[:ka].T, Vt[ka:].T, Pta, len(G))
            G.append(Pta.T @ Pta)
        La, sa, Wa, Ka, Pta, g = cache[key]
        Ls.append(La); sig_a.append(sa); Ws.append(Wa); Ks.append(Ka); Pt.append(Pta); gi.append(g)
    G, gi = np.stack(G), np.array(gi)                            # (schedules, M, M), (N,)
    k = np.array([len(s) for s in sig_a])
    K = int(k.sum())
    R_star = int(np.sum(k - 1) - (M - 1))
    if not (M >= 2 and k.min() >= 1 and 2 <= R <= min(p, M)):
        raise ValueError(f'need M>=2, k_a>=1, 2<=R<=min(p,M): M={M}, min k_a={k.min()}, p={p}, R={R}')
    if R > R_star:
        raise ValueError(f'R={R} exceeds the rank budget R*={R_star}')
    Kall = np.hstack(Ks)
    if Kall.shape[1] == 0:
        Qc = np.eye(M)
    else:
        Uk = np.linalg.svd(Kall, full_matrices=True)[0]
        Qc = Uk[:, numerical_rank(Kall, tau):].T                 # (M0, M)
    M0 = Qc.shape[0]

    # Step 2: test stitching.
    if k.max() == M:
        r_max = M - 1
        stitching = 'holds: a schedule is unisolvent'
    else:
        r_max = 0
        for _ in range(STITCH_TRIALS):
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
    data_sq = rho0_sq + float(np.sum(Yt ** 2))
    _, sig, Vt = np.linalg.svd(Yt, full_matrices=False)
    if len(sig) < R or sig[R - 1] <= tau * sig[0]:
        raise ValueError('the compressed data have numerical rank below R')
    gamma = float(sig[R] / sig[R - 1]) if len(sig) > R else 0.0
    rhoR_sq = float(np.sum(Yt ** 2) - np.sum(sig[:R] ** 2))
    off = np.r_[0, np.cumsum(k)]

    def thetas(Q):
        return np.stack([Q[off[a]:off[a + 1]].T @ Pt[a] for a in range(N)])   # (N, r, M)

    Theta_R = thetas(Vt[:R].T)                                   # the top-R subspace of the data

    # Step 4: find the atoms, by deflation.
    def G_of(u):                                                 # G(u) = sum_a u_a^2 G_a
        return np.einsum('g,gmn->mn', np.bincount(gi, weights=u ** 2, minlength=len(G)), G)

    def F_value(Th, u, c):
        num = np.sum((np.einsum('a,arm->rm', u, Th) @ c) ** 2)
        den = c @ G_of(u) @ c
        return 1.0 - num / den if den > 0 else np.nan

    def G_plus(u):
        lam, Wd = eigh(G_of(u))
        if lam[-1] <= 0:
            return None
        keep = lam > tau ** 2 * lam[-1]
        return (Wd[:, keep] / lam[keep]) @ Wd[:, keep].T

    def update_u(Th, c):
        g = Th @ c                                               # (N, r)
        n = np.einsum('m,gmn,n->g', c, G, c)[gi]                 # c^T G_a c
        if n.max() <= 0:
            return None
        act = n > tau ** 2 * n.max()
        _, Vg = eigh((g[act].T / n[act]) @ g[act])
        u = np.zeros(N)
        u[act] = g[act] @ Vg[:, -1] / n[act]
        nu = np.linalg.norm(u)
        return u / nu if nu > 0 else None

    def update_c(Th, u):
        Gp = G_plus(u)
        if Gp is None:
            return None, np.nan
        Tu = np.einsum('a,arm->rm', u, Th)
        lam, Vy = eigh(Tu @ Gp @ Tu.T)
        c = Gp @ Tu.T @ Vy[:, -1]
        nc = np.linalg.norm(c)
        return (c / nc if nc > 0 else None), max(0.0, 1.0 - lam[-1])

    def run(Th, u, c):
        u, c = u / np.linalg.norm(u), c / np.linalg.norm(c)
        F_prev = F_value(Th, u, c)
        for _ in range(I_max):
            u = update_u(Th, c)
            if u is None:
                return None
            c, F = update_c(Th, u)
            if c is None:
                return None
            if abs(F - F_prev) < eps:
                return u, c, F, True
            F_prev = F
        return u, c, F, False

    def atoms(U, C):
        return np.column_stack([np.concatenate([U[a, s] * (Pt[a] @ C[:, s]) for a in range(N)])
                                for s in range(U.shape[1])])

    Yres, log, us, cs, vs, betas = Yt.copy(), [], [], [], [], []
    n_imax = n_failed = 0
    for s_ in range(R):
        r = R - s_
        Pr, sr, Qrt = np.linalg.svd(Yres, full_matrices=False)
        if sr[r - 1] <= tau * sr[0]:
            raise ValueError(f'the residual at deflation step {s_ + 1} has numerical rank below {r}')
        Qs = Qrt[:r].T
        Th = thetas(Qs)
        best, n_conv = None, 0
        for _ in range(J):
            res = run(Th, rng.standard_normal(N), rng.standard_normal(M))
            if res is None:
                n_failed += 1
                continue
            u, c, F, converged = res
            if not converged:
                n_imax += 1
                continue
            n_conv += 1
            if best is None or F < best[2]:
                best = (u, c, F)
        if best is None:
            raise RuntimeError(f'no start converged at deflation step {s_ + 1}')
        u, c, F = best
        alpha = atoms(u[:, None], c[:, None])[:, 0]
        # The map whose projection of the residual is the atom: v ~ (Y_res^T)^+ alpha, on the top-r subspace.
        v = Pr[:, :r] @ (Qs.T @ alpha / sr[:r])
        v /= np.linalg.norm(v)
        beta = float(v @ Yres @ alpha / (alpha @ alpha))
        Yres = Yres - np.outer(v, v @ Yres)
        us.append(u); cs.append(c); vs.append(v); betas.append(beta)
        log.append(dict(step=s_ + 1, subspace_dim=r, F_step=float(F), F_full=float(F_value(Theta_R, u, c)),
                        n_converged=n_conv))

    # Step 5: the factors, then least squares with orthonormal maps.
    U, V, C = np.column_stack(us) * betas, np.column_stack(vs), np.column_stack(cs)
    q = np.sqrt(np.einsum('ms,mn,ns->s', C, gram, C))
    C, U = C / q, U * q
    explained_deflation = 1 - (rho0_sq + np.sum((Yt - V @ atoms(U, C).T) ** 2)) / data_sq
    ref = refine(Y, Phi, U, V, C, gram, iters=iters, tol=tol)
    U, V, C = signs(ref['U'], ref['V'], ref['C'], Phi)
    resid = np.sqrt(max(rho0_sq, 0) + np.sum((Yt - V @ atoms(U, C).T) ** 2))

    # Step 6: check identifiability (of the fitted quasi-tensor).
    def pairs_rank_two(A):
        return all(numerical_rank(A[:, [i, j]], tau) == 2 for i in range(R) for j in range(i + 1, R))

    QC = Qc @ C
    kU, mU = kruskal_rank(U, tau)
    kV, mV = kruskal_rank(V, tau)
    kW, mW = kruskal_rank(QC, tau) if M0 else (0, 0.0)
    rank_V, rank_C = numerical_rank(V, tau), numerical_rank(C, tau)
    nonzero_u = bool(np.all(np.abs(U) > tau * np.max(np.abs(U), axis=0)))
    Un = U / np.linalg.norm(U, axis=0)
    nQC = np.linalg.norm(QC, axis=0)
    alt_i = numerical_rank(QC, tau) == R and pairs_rank_two(Un)
    alt_ii = (numerical_rank(Un, tau) == R and bool(np.all(nQC > 0))
              and pairs_rank_two(QC / np.where(nQC > 0, nQC, 1)))
    ranks = rank_V == R and rank_C == R

    # Step 7: report.
    return dict(U=U, V=V, C=C, F=np.array([d['F_full'] for d in log]), deflation=log,
                residual=resid, lower_bound=np.sqrt(max(rho0_sq, 0) + max(rhoR_sq, 0)), data_norm=np.sqrt(data_sq),
                explained=float(1 - resid ** 2 / data_sq), explained_deflation=float(explained_deflation),
                explained_bound=float(1 - (max(rho0_sq, 0) + max(rhoR_sq, 0)) / data_sq),
                refine=dict(n_iter=ref['n_iter'], converged=ref['converged']),
                orthonormality=float(np.abs(V.T @ V - np.eye(R)).max()),
                rank_V=rank_V, rank_C=rank_C,
                kruskal=dict(k_U=kU, k_V=kV, k_QcC=kW, margin_U=mU, margin_V=mV, margin_QcC=mW, needed=2 * R + 2),
                checks=dict(ranks=bool(ranks), nonzero_u=nonzero_u, kruskal=bool(kU + kV + kW >= 2 * R + 2),
                            alt_i=bool(alt_i), alt_ii=bool(alt_ii)),
                identifiable=bool(ranks and nonzero_u and (alt_i or alt_ii)),
                k=k, K=K, R_star=R_star, M0=M0, r_max=r_max, stitching=stitching, sigma=sig, gamma=gamma,
                rho0=np.sqrt(max(rho0_sq, 0)), rhoR=np.sqrt(max(rhoR_sq, 0)),
                J_used=J * R, n_imax=n_imax, n_failed=n_failed)


def signs(U, V, C, Phi):
    """Sign convention: the largest |phi_s| over the observed times is positive, and so is the largest weight of
    v_s; u_s takes the signs."""
    B = np.vstack(list({id(P): P for P in Phi}.values()))
    s = np.arange(C.shape[1])
    pk = B @ C
    f = np.sign(pk[np.argmax(np.abs(pk), axis=0), s])
    g = np.sign(V[np.argmax(np.abs(V), axis=0), s])
    return U * (f * g), V * g, C * f


# ----------------------------------------------------- least squares, V^T V = I

def refine(Y, Phi, U, V, C, gram, *, iters=3000, tol=1e-10):
    """Least squares with orthonormal maps by alternating exact steps (Step 5), from the given factors.

    Minimizes sum_a ||Y_a - V diag(u_a) (Phi_a C)^T||_F^2 over U (N, R), V (p, R) with V^T V = I, and C (M, R).
    Each sweep:
      V: the orthogonal Procrustes solution, V = polar factor of sum_a Y_a B_a with B_a = Phi_a C diag(u_a);
         it is exact because ||V B_a^T|| does not depend on an orthonormal V;
      U, then C: least squares;
      then ||phi_s||_L2 = 1, the scale going to u_s.
    Stops when the objective changes by less than tol of itself, or after iters sweeps. When all Phi_a are one
    object (a common schedule), the steps run on stacked arrays.
    Returns dict(U, V, C, explained, n_iter, converged).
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

    def objective():
        if common:
            return float(np.sum((Ys - np.einsum('ps,as,ls->apl', V, U, P0 @ C, optimize=True)) ** 2))
        return sum(np.sum((Y[a] - (V * U[a]) @ (Phi[a] @ C).T) ** 2) for a in range(N))

    prev, converged, it = objective(), False, 0
    obj = prev
    for it in range(1, iters + 1):
        if common:
            H = P0 @ C
            S = np.einsum('apl,ls,as->ps', Ys, H, U, optimize=True)
        else:
            S = sum(Y[a] @ ((Phi[a] @ C) * U[a]) for a in range(N))
        Pm, _, Qt = np.linalg.svd(S, full_matrices=False)
        V = Pm @ Qt
        VtV = V.T @ V
        if common:
            U = np.linalg.lstsq(VtV * (H.T @ H), np.einsum('js,ajk,ks->as', V, Ys, H, optimize=True).T,
                                rcond=None)[0].T
        else:
            for a in range(N):
                Ha = Phi[a] @ C
                U[a] = np.linalg.lstsq(VtV * (Ha.T @ Ha), np.einsum('js,jk,ks->s', V, Y[a], Ha), rcond=None)[0]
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
    return dict(U=U, V=V, C=C, explained=float(1 - obj / data_sq), n_iter=it, converged=converged)
