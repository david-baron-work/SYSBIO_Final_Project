# Orthogonal OLIFT

`olift.py` is the clean orthogonal OLIFT: the algorithm alone, with orthonormal feature maps (Vᵀ V = I). It is
the exact file used in every orthogonal-OLIFT run of the project: the simulations, the evaluation metrics, the
bootstrap, the jackknife and cross-validation, and the comparison with MSPM. It needs only Python 3, numpy and scipy.

It is not the `olift.py` in `../code/`. That file is the older, general version that produced the report's main
fit (its deflation search followed by `als_refine(orthogonal=True)`). On the running EMG at R = 5 both give the
same fit (every module, curve and score |cos| 1.000), and on 480 simulated datasets with orthonormal maps they
gave identical fits.

## The model

The data are N realizations. Realization a is a p × ℓ_a matrix Y_a: p features observed at ℓ_a times
t_a1, …, t_aℓ_a. The times may differ between realizations. OLIFT models each realization as a sum of R
components:

```
Y_a(j, k) ≈ Σ_s  u_s(a) · v_s(j) · φ_s(t_ak),      s = 1, …, R
φ_s(t)    = Σ_m  c_s(m) · ψ_m(t)
```

In matrix form, Y_a ≈ V diag(u_a) (Φ_a C)ᵀ, with Φ_a = [ψ_m(t_ak)] the basis evaluated at realization a's times.

| Factor | Size | Meaning |
|---|---|---|
| V = [v_1 … v_R] | p × R | Feature maps: which features move together in each component. Orthonormal, Vᵀ V = I. |
| C = [c_1 … c_R] | M × R | Coefficients of the curves φ_s in a fixed basis ψ_1, …, ψ_M. Each φ_s has unit L² norm. |
| U = [u_1 … u_R] | N × R | Loadings: how strongly each realization expresses each component. They carry the scale and the sign. |

Each component is one fixed pattern over features (v_s) times one fixed curve over time (φ_s), and only its
amplitude u_s(a) changes from realization to realization. The curves are smooth functions, so realizations
observed at different or irregular times share one set of curves.

In the running EMG of Santuz et al. (2018), a realization is one gait cycle (7,020 cycles), the features are 13
leg muscles observed at 200 points per cycle, and the basis is periodic Fourier with M = 15. Then v_s is a muscle
module, φ_s its activation curve over the cycle, and u_s(a) its strength in cycle a.

**What the orthonormal maps do.** Two components can never share a map direction, so the fit cannot return near
duplicates. When the true maps overlap (two components using the same features), the constraint distorts them:
the fitted maps are the closest orthonormal set, not the true maps.

## How it is fitted

The fit is the least-squares problem

```
minimize over U, V, C    Σ_a ‖Y_a − V diag(u_a) (Φ_a C)ᵀ‖²_F     subject to  Vᵀ V = I
```

This problem is not convex, so a plain alternating least-squares fit from a random start can stop in a poor local
minimum. OLIFT first finds the components with a spectral search, then refines them by least squares.

1. **Compress.** Each Y_a is projected onto the span of the basis at its own times, and the results are placed
   side by side in one p × K matrix Ỹ. The part of the data outside the basis cannot be fitted by any curve and is
   set aside.
2. **Find the components one at a time (deflation, as in MCPCA).** At step s the algorithm takes the top
   (R − s + 1)-dimensional row space of the current residual and looks for the rank-one "atom" closest to it. An
   atom is a pair (u, c): the curve with coefficients c, scaled by u(a) in each realization. Its distance to the
   subspace is

   ```
   F(u, c) = sin²(angle between the atom and the subspace)
   ```

   0 means the atom lies in the subspace. F is minimized by alternating exact updates of u and of c (each an
   eigenvalue problem) from J = 200 random starts, and the start with the lowest F wins. Its map v_s is the
   direction whose projection of the residual is that atom. Then v_s is removed from the residual,
   Y_res ← (I − v_s v_sᵀ) Y_res. With orthonormal maps this removes exactly the component found and nothing else,
   even when the atoms themselves are not orthogonal.
3. **Refine by least squares.** Starting from the deflation's factors, alternate exact steps until the objective
   changes by less than 1e-10 of itself: V by orthogonal Procrustes (the SVD of Σ_a Y_a Φ_a C diag(u_a)), then U
   and C by least squares, then rescale each φ_s to unit norm.
4. **Fix the signs and check identifiability.** The largest-magnitude value of each φ_s (over the observed times)
   and the largest-magnitude weight of each v_s are made positive; u_s takes the signs. The fit is checked for a
   unique decomposition: full ranks, nonzero loadings, and the conditions of the uniqueness theorem. Kruskal's
   condition is also reported, with margins that show how close each rank condition is to failing.

`explained` is 1 − residual² / ‖Y‖². `explained_bound` is the most that any rank-R fit could explain (the top R
singular values of Ỹ), so the gap between the two is the price of the model's structure.

## Use

```python
import olift

basis = olift.periodic_fourier_basis(0.0, 1.0, 15)       # or BSplineBasis, legendre_basis, fourier_basis, gamma_basis
Phi = [basis(t_a) for t_a in times]                       # one (ell_a, M) matrix per realization
out = olift.fit_olift(Y, Phi, R, basis.gram)              # Y: list of (p, ell_a) arrays
U, V, C = out['U'], out['V'], out['C']                    # V.T @ V = I
phi = basis(t_grid) @ C                                   # the curves phi_s on a grid
```

| Setting | Default | Role |
|---|---|---|
| `R` | (required) | Number of components, 2 ≤ R ≤ min(p, M) |
| `J` | 200 | Random starts per deflation step |
| `I_max` | 5000 | Largest number of sweeps of one start |
| `eps` | 1e-12 | A start has converged when F changes by less than this in a sweep |
| `tau` | 1e-6 | Rank and pseudo-inverse cutoff, relative to the largest singular value |
| `rng` | 0 | Seed of the random starts, so a refit reproduces the factors exactly |
| `iters`, `tol` | 3000, 1e-10 | Stopping rules of the least-squares refinement |

Only R and J are modelling choices; the rest are numerical controls.

`fit_olift` returns a dict with:
- the factors `U`, `V`, `C`, and `orthonormality`, the largest |Vᵀ V − I|;
- the per-step `deflation` log, with F on each step's subspace and on the full top-R subspace;
- `explained_deflation` (before refinement), `explained` (after) and `explained_bound`, plus `residual` and
  `lower_bound`;
- the identifiability checks: `rank_V`, `rank_C`, `kruskal` (ranks and margins), `checks` and `identifiable`.

The file also provides `refine` (the least-squares step on its own), `signs`, `predict` (the fitted block of one
realization), `match` (pairs estimated with true components by |cos|) and `kruskal_rank`.
