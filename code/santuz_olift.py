"""OLIFT on the running EMG of Santuz et al. (2018): does it recover the paper's four synergies?

Data: FILT_EMG of the 270 trials in data/santuz2018, the processed, phase-aligned envelopes. Each
realization a is one gait cycle (8100 in all); Y_a is 13 muscles x 200 points (100 stance + 100
swing), at phases t_k = k/200 of a cycle of period 1.
Fits:
  * uncentred: Y_a as given, so the mean gait pattern is kept;
  * centred: Y_a - Ybar, with Ybar(j, t) the mean over all 8100 cycles. Ybar is saved; adding it
    back to the fit reconstructs the envelopes.
OLIFT: periodic Fourier basis on [0, 1) (olift.periodic_fourier_basis, constant included), M = 15
(7 harmonics; --M to change, odd M gives whole harmonics); search = deflation, J = 200, I_max = 5000, tau 1e-6, eps 1e-12, rng 0, no
near-orthogonality, maps at least 10 degrees apart, no ALS; R = 3, 4, 5.
Signs: phi_s is made to peak positive and v_s to have its largest-magnitude weight positive; u_s
carries the remaining sign.
Targets (santuz_precheck.targets): for each class (weight acceptance, propulsion, early swing, late
swing), the mean module and mean primitive over the trials in which it is a fundamental synergy.
Score, fixed before fitting: cos_v = cosine of v_s with the target module, cos_phi = cosine of phi_s
(200 points) with the target primitive. Components and targets are paired by the assignment that
maximizes the sum of cos_v + cos_phi. A target is recovered if its component has cos_v >= 0.85 and
cos_phi >= 0.85, partly recovered if both are >= 0.7.
Also reported per component: the peak of phi_s, the share of squared norm in negative entries of
v_s and of phi_s, the share of u_s > 0 and the unmixing row of V^+ (muscle weights that turn Y_a
into u_s(a) phi_s(t)); per fit: explained energy and its upper bound at rank R, identifiability
flags, Kruskal margins and the deflation log. Factors are saved as npz.

  python santuz_olift.py [--data data/santuz2018] [--out results/santuz_olift] [--R 3 4 5] [--J 200]
                         [--versions uncentred centred] [--exclude P0015 ...] [--drop FIRST LAST] [--rescale]
                         [--targets targets.npz] [--orthogonal] [--envelopes cleaned.npz:Y_after]
--orthogonal refines each OLIFT fit by ALS with orthonormal maps v_s (olift.als_refine with
orthogonal=True, an orthogonal Procrustes V-step); the report then describes the refined fit.
--drop leaves points FIRST..LAST out of every cycle: each realization's schedule simply skips them,
the basis still spans the whole cycle, and curves are scored on the kept points only. --rescale
then scales each muscle of each trial to its maximum over the kept points.
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

import olift
from santuz_precheck import CLASSES, MUSCLES, NC, P, classify, load, targets

M = 15


def signs(U, V, C, phi, keep=slice(None)):
    """phi_s peaks positive (over the points keep), v_s has its largest-magnitude weight positive; U
    takes the signs."""
    U, V, C, phi = U.copy(), V.copy(), C.copy(), phi.copy()
    for s in range(V.shape[1]):
        pk = phi[keep, s]
        f = np.sign(pk[np.argmax(np.abs(pk))])
        g = np.sign(V[np.argmax(np.abs(V[:, s])), s])
        phi[:, s] *= f
        C[:, s] *= f
        V[:, s] *= g
        U[:, s] *= f * g
    return U, V, C, phi


def cosine(x, y):
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def score(V, phi, tg, keep=slice(None)):
    """cos_v, cos_phi (R x 4; curves compared over the points keep) and the pairing of components with
    targets."""
    cv = np.array([[V[:, s] @ m for m, _ in tg] for s in range(V.shape[1])])
    cp = np.array([[cosine(phi[keep, s], h[keep]) for _, h in tg] for s in range(V.shape[1])])
    rows, cols = linear_sum_assignment(-(cv + cp))
    return cv, cp, dict(zip(cols.tolist(), rows.tolist()))


def verdict(cv, cp):
    return 'recovered' if min(cv, cp) >= 0.85 else 'partly' if min(cv, cp) >= 0.7 else 'no'


def neg_share(x):
    return float(np.sum(x[x < 0] ** 2) / np.sum(x ** 2))


def render(V, phi, U, cv, cp, pair, tg, title, out, gap=None):
    R = V.shape[1]
    of = {s: k for k, s in pair.items()}
    fig, ax = plt.subplots(R, 3, figsize=(15, 2.9 * R), gridspec_kw=dict(width_ratios=[1.2, 1.2, 0.8]),
                           squeeze=False)
    tp = np.arange(P)
    for s in range(R):
        k = of.get(s)
        lab = f'{CLASSES[k]}: cos_v {cv[s, k]:.2f}, cos_phi {cp[s, k]:.2f}' if k is not None else 'unpaired'
        ax[s, 0].bar(MUSCLES, V[:, s], color='C0')
        if k is not None:
            ax[s, 0].plot(MUSCLES, tg[k][0], 'k_', ms=14, mew=2, label='target')
            ax[s, 0].legend(fontsize=7)
        ax[s, 0].axhline(0, color='k', lw=0.6)
        ax[s, 0].set(ylabel='weight', title=f'v_{s + 1} ({lab})')
        ax[s, 1].plot(tp, phi[:, s], color='C1', label='phi')
        if k is not None:
            ax[s, 1].plot(tp, tg[k][1] * np.linalg.norm(phi[:, s]), 'k--', lw=1, label='target')
        ax[s, 1].axhline(0, color='k', lw=0.6)
        ax[s, 1].axvline(100, color='k', lw=0.8)
        if gap is not None:
            ax[s, 1].axvspan(*gap, color='k', alpha=0.12, label='dropped')
        ax[s, 1].legend(fontsize=7)
        ax[s, 1].set(xlabel='points (stance | swing)', title=f'phi_{s + 1}')
        ax[s, 2].hist(U[:, s], bins=60, color='C2')
        ax[s, 2].axvline(0, color='k', lw=0.6)
        ax[s, 2].set(title=f'u_{s + 1} over cycles')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/santuz2018')
    ap.add_argument('--out', default='results/santuz_olift')
    ap.add_argument('--R', type=int, nargs='+', default=[3, 4, 5])
    ap.add_argument('--J', type=int, default=200)
    ap.add_argument('--M', type=int, default=M, help='number of periodic Fourier functions')
    ap.add_argument('--versions', nargs='+', default=['uncentred', 'centred'], choices=['uncentred', 'centred'])
    ap.add_argument('--exclude', nargs='*', default=[], help='runner codes to leave out, e.g. P0015')
    ap.add_argument('--envelopes', help="'file.npz[:key]' of envelopes replacing FILT_EMG (santuz_precheck.load)")
    ap.add_argument('--drop', type=int, nargs=2, default=None, metavar=('FIRST', 'LAST'),
                    help='leave points FIRST..LAST out of every cycle (the basis still spans the whole cycle)')
    ap.add_argument('--rescale', action='store_true',
                    help='with --drop: scale each muscle of each trial to its maximum over the kept points')
    ap.add_argument('--targets', help="targets.npz of santuz_nmf.py clean, instead of the paper's synergies")
    ap.add_argument('--orthogonal', action='store_true',
                    help='refine each OLIFT fit by ALS with orthonormal maps v_s (olift.als_refine(orthogonal=True))')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    trials, _ = load(a.data, a.exclude, a.envelopes)
    _, _, _, cls, _, _ = classify(trials)
    tg = targets(trials, cls)
    if a.targets:
        tf = np.load(a.targets)
        tg = list(zip(tf['modules'], tf['primitives']))
    keep = np.setdiff1d(np.arange(P), np.arange(a.drop[0], a.drop[1] + 1)) if a.drop else np.arange(P)
    Ys = [t['Y'][:, :, keep] for t in trials]
    if a.rescale:
        Ys = [y / y.max((0, 2))[None, :, None] for y in Ys]
    Yall = np.concatenate(Ys)                                                # (cycles, 13, kept points)
    Ybar = Yall.mean(0)
    tgrid = np.arange(P) / P
    basis = olift.periodic_fourier_basis(0.0, 1.0, a.M)
    Bfull = basis(tgrid)
    B = Bfull[keep]
    Phi = [B] * len(Yall)
    np.savez_compressed(os.path.join(a.out, 'mean.npz'), Ybar=Ybar, t=tgrid[keep], keep=keep, muscles=MUSCLES)
    total = float(np.sum(Yall ** 2))
    rep, summary = [f'OLIFT on {len(Yall)} gait cycles ({len(trials)} trials), periodic Fourier M = {a.M}, J = {a.J}'
                    + (f'; runners left out: {" ".join(a.exclude)}' if a.exclude else '')
                    + (f'; points {a.drop[0]}-{a.drop[1]} left out of every cycle (curves scored on the other '
                       f'{len(keep)})' if a.drop else '') + ('; each muscle rescaled to its maximum over the kept points'
                                                            if a.rescale else '')
                    + (f'; targets from {a.targets}' if a.targets else '')
                    + (f'; envelopes from {a.envelopes}' if a.envelopes else '')], []
    for version in a.versions:
        Y = list(Yall - Ybar) if version == 'centred' else list(Yall)
        ss_y = float(sum(np.sum(y ** 2) for y in Y))
        for R in a.R:
            t0 = time.time()
            out = olift.fit_olift(Y, Phi, R, basis.gram, J=a.J, I_max=5000, rng=0, near_orthogonality=False,
                                  min_map_angle=10, search='deflation')
            secs = time.time() - t0
            tag = f'{version}_R{R}'
            if not out.get('complete'):
                rep.append(f'\n{tag}: incomplete ({out.get("invalid", "fewer than R atoms")}), {secs:.0f} s')
                continue
            fac, orth = (out['U'], out['V'], out['C']), None
            if a.orthogonal:
                t1 = time.time()
                orth = olift.als_refine(Y, Phi, *fac, basis.gram, orthogonal=True)
                fac = (orth['U'], orth['V'], orth['C'])
                (kU, mU), (kC, mC) = olift.kruskal_rank(orth['U'], 1e-6), olift.kruskal_rank(orth['C'], 1e-6)
                orth = dict(seconds=time.time() - t1, n_iter=orth['n_iter'], converged=orth['converged'],
                            explained=orth['explained'], k_U=kU, margin_U=float(mU), k_C=kC, margin_C=float(mC),
                            kruskal_ok=bool(kU + R + kC >= 2 * R + 2))
            U, V, C, phi = signs(*fac, Bfull @ fac[2], keep)
            cv, cp, pair = score(V, phi, tg, keep)
            dn2 = out['data_norm'] ** 2
            rec = dict(version=version, R=R, seconds=secs, explained=1 - out['residual'] ** 2 / dn2,
                       explained_bound=1 - out['lower_bound'] ** 2 / dn2,
                       identifiable=out['identifiable'], checks=out['checks'],
                       kruskal={k: (float(v) if isinstance(v, (float, np.floating)) else v)
                                for k, v in out['kruskal'].items()},
                       min_map_angle_deg=out['min_map_angle_deg'], gamma=out['gamma'],
                       deflation=[{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}
                                  for d in out['deflation']],
                       components=[], targets={})
            if version == 'centred':
                rec['explained_of_envelopes_with_mean'] = 1 - out['residual'] ** 2 / total
            if orth:
                rec.update(explained_start=rec['explained'], explained=orth['explained'], orthogonal=orth,
                           min_map_angle_deg=90.0)
                if version == 'centred':
                    rec['explained_of_envelopes_with_mean'] = 1 - (1 - orth['explained']) * ss_y / total
            Vp = np.linalg.pinv(V)
            for s in range(R):
                rec['components'].append(dict(peak=int(keep[np.argmax(phi[keep, s])]), neg_v=neg_share(V[:, s]),
                                              neg_phi=neg_share(phi[keep, s]), u_pos=float(np.mean(U[:, s] > 0)),
                                              v=dict(zip(MUSCLES, V[:, s].round(3).tolist())),
                                              unmix=dict(zip(MUSCLES, Vp[s].round(3).tolist()))))
            for k in range(4):
                s = pair.get(k)
                rec['targets'][CLASSES[k]] = (dict(component=s + 1, cos_v=float(cv[s, k]), cos_phi=float(cp[s, k]),
                                                   verdict=verdict(cv[s, k], cp[s, k]))
                                              if s is not None else dict(component=None, verdict='no'))
            summary.append(rec)
            np.savez_compressed(os.path.join(a.out, f'{tag}.npz'), U=U, V=V, C=C, phi=phi, t=tgrid, keep=keep)
            render(V, phi, U, cv, cp, pair, tg, f'OLIFT {version}, R = {R}', os.path.join(a.out, f'{tag}.png'),
                   gap=tuple(a.drop) if a.drop else None)
            lines = [f'\n{tag} ({secs:.0f} s): explained {rec["explained"]:.3f} (bound at rank R '
                     f'{rec["explained_bound"]:.3f})'
                     + (f'; envelopes explained by mean + fit {rec["explained_of_envelopes_with_mean"]:.3f}'
                        if version == 'centred' else '')
                     + f'; identifiable {rec["identifiable"]}; Kruskal k_U {rec["kruskal"]["k_U"]} (margin '
                     f'{rec["kruskal"]["margin_U"]:.3f}), k_V {rec["kruskal"]["k_V"]} (margin '
                     f'{rec["kruskal"]["margin_V"]:.3f}); smallest map angle {rec["min_map_angle_deg"]:.1f} deg']
            if orth:
                lines[0] = lines[0].replace('; identifiable', '; unconstrained OLIFT start: explained '
                                            f'{rec["explained_start"]:.3f}, identifiable').replace(
                    f'smallest map angle {rec["min_map_angle_deg"]:.1f} deg', 'maps orthonormal after refinement')
                lines.append(f'  orthogonal maps (ALS, {orth["n_iter"]} sweeps, converged {orth["converged"]}, '
                             f'{orth["seconds"]:.0f} s): Kruskal k_U {orth["k_U"]} (margin {orth["margin_U"]:.3f}), k_V {R}, '
                             f'k_C {orth["k_C"]} (margin {orth["margin_C"]:.3f}); k_U + k_V + k_C >= 2R + 2: '
                             f'{orth["kruskal_ok"]}')
            lines.append('  deflation F per step: ' + ', '.join(f'{d["F_step"]:.1e}' for d in rec['deflation'])
                         + '; map test passed: ' + ', '.join(str(d['angle_test_passed']) for d in rec['deflation']))
            for k in range(4):
                d = rec['targets'][CLASSES[k]]
                lines.append(f'  {CLASSES[k]:18s} ' + (f'component {d["component"]}: cos_v {d["cos_v"]:+.2f}, cos_phi '
                                                      f'{d["cos_phi"]:+.2f} -> {d["verdict"]}'
                                                      if d['component'] else 'no component'))
            for s, c in enumerate(rec['components']):
                top = ', '.join(f'{m} {w:+.2f}' for m, w in sorted(c['v'].items(), key=lambda x: -abs(x[1]))[:4])
                lines.append(f'  component {s + 1}: phi peak {c["peak"]:3d}; negative share v {c["neg_v"]:.2f}, phi '
                             f'{c["neg_phi"]:.2f}; u > 0 in {c["u_pos"]:.0%} of cycles; top weights {top}')
            rep += lines
            print('\n'.join(lines), flush=True)
            with open(os.path.join(a.out, 'report.txt'), 'w') as fh:
                fh.write('\n'.join(rep) + '\n')
            with open(os.path.join(a.out, 'summary.json'), 'w') as fh:
                json.dump(summary, fh, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))


if __name__ == '__main__':
    main()
