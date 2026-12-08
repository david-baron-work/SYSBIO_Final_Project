"""Pre-check before fitting OLIFT to the running EMG of Santuz et al. (2018, Front. Physiol. 9:1509).

OLIFT separates two synergies only if their amplitudes vary differently across realizations (gait
cycles or trials), centered or not. This asks whether the paper's own NMF output shows that
variation, and how much of the variation in the envelopes is amplitude-like. Nothing here uses OLIFT.

Data (data/santuz2018, from dataset.rar of Zenodo 10.5281/zenodo.1254380): for each of 270 trials
(135 runners x 2), FILT_EMG (30 cycles x 200 points, 100 stance + 100 swing, 13 muscles) and the
trial's NMF synergies W (13 x r, unit-norm columns) and H (r x 6000).

Rules, fixed before any OLIFT fit:
  * Mean primitive h_s: H_s averaged over the 30 cycles. It is fundamental if the points where
    h_s >= max(h_s)/2 form one circular run (one peak), combined otherwise.
  * Phase class of a fundamental synergy: k-means (k = 4) on the circular peak position of h_s,
    pooled over trials, started at the quarter centres and named in gait order: weight acceptance,
    propulsion, early swing, late swing. A trial with two fundamentals in one class keeps the one
    with the larger ||h_s||.
  * Amplitude of synergy s in cycle c: a_s(c) = mean over the cycle of H_s (||W_s|| = 1).
Reported:
  1. classification: counts, class peak positions and spread, the mean module of each class and
     the cosine of each trial's module with it;
  2. energy of FILT_EMG: grand mean, between runners, between a runner's two trials, and cycle to
     cycle within trials;
  3. amplitude variation (coefficient of variation) of the four classes, within and across trials;
  4. amplitude independence, for the trials with all four classes: pairwise correlations, and for
     the centred, column-normalized amplitude matrix sigma_min/sigma_max (as the margins of
     olift.kruskal_rank) and the share of its first direction (1: all four in lockstep; 0.25: fully
     independent); within trials (cycles), across trials (trial means) and pooled over cycles;
  5. amplitude-like variation: the share of the centred variation captured by rescaling fixed
     synergy patterns W_s h_s^T. Within trials, the trial's own r patterns per cycle, next to NMF
     (which also lets shapes change) and to the best r patterns (PCA). Across trials and pooled
     over cycles, the four class-mean patterns, next to the best 4 patterns (PCA);
  6. timing: spread of each class's peak, cycle to cycle and across trials, against its burst
     width (points above half maximum).

  python santuz_precheck.py [--data data/santuz2018] [--out results/santuz_precheck] [--exclude P0015 ...]
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

MUSCLES = ['ME', 'MA', 'FL', 'RF', 'VM', 'VL', 'ST', 'BF', 'TA', 'PL', 'GM', 'GL', 'SO']
CLASSES = ['weight acceptance', 'propulsion', 'early swing', 'late swing']
P, NC = 200, 30                   # points per cycle (100 stance + 100 swing), cycles per trial


def load(data, exclude=(), envelopes=None):
    """Trials as dicts: name, runner, Y (cycles, muscles, points), W (13, r), H (r, cycles, points).
    Runners in exclude (codes such as P0015) are left out. envelopes: 'file.npz[:key]' with arrays
    names and key (default Y_after; trials, 30, 13, 200, cycles last-first as FILT_EMG), whose
    envelopes replace FILT_EMG's (e.g. santuz_jolt.py's cleaned.npz)."""
    syn = os.path.join(data, 'Muscle synergies', 'ASCII')
    trials, skipped = [], []
    for f in sorted(glob.glob(os.path.join(data, 'EMG', 'Filtered', 'ASCII', 'FILT_EMG_*.dat'))):
        name = re.search(r'P\d{4}_0[12]', os.path.basename(f)).group(0)
        if name[:5] in exclude:
            continue
        Y = np.loadtxt(f, skiprows=1, usecols=range(2, 15))
        fw = os.path.join(syn, f'SYNS_W_{name}.dat')
        with open(fw) as fh:
            r = len(fh.readline().split())
        W = np.loadtxt(fw, skiprows=1, usecols=range(1, r + 1), ndmin=2)
        H = np.loadtxt(os.path.join(syn, f'SYNS_H_{name}.dat'), skiprows=1, usecols=range(1, NC * P + 1),
                       ndmin=2)
        if Y.shape != (NC * P, 13) or W.shape != (13, r) or H.shape != (r, NC * P):
            skipped.append(name)
            continue
        trials.append(dict(name=name, runner=name[:5], Y=Y.reshape(NC, P, 13).transpose(0, 2, 1), W=W,
                           H=H.reshape(r, NC, P)))
    if envelopes:
        path, _, key = envelopes.partition(':')
        f = np.load(path)
        idx = {str(n): i for i, n in enumerate(f['names'])}
        arr = f[key or 'Y_after']
        for t in trials:
            t['Y'] = arr[idx[t['name']]].astype(float)
    return trials, skipped


def peak_runs(h):
    """Number of circular runs of h >= max(h)/2; 1 means a single peak."""
    m = h >= h.max() / 2
    return max(int(np.sum(m & ~np.roll(m, 1))), 1)


def circ_sd(idx):
    """Circular standard deviation, in points, of peak positions idx (0..P-1)."""
    R = np.abs(np.mean(np.exp(2j * np.pi * np.asarray(idx) / P)))
    return float(np.sqrt(-2 * np.log(max(R, 1e-12))) * P / (2 * np.pi))


def to_points(angle):
    return float((angle % (2 * np.pi)) * P / (2 * np.pi))


def kmeans_circle(theta, centers, iters=200):
    for _ in range(iters):
        lab = np.abs(np.angle(np.exp(1j * (theta[:, None] - centers)))).argmin(1)
        new = np.array([np.angle(np.mean(np.exp(1j * theta[lab == k]))) if np.any(lab == k) else centers[k]
                        for k in range(len(centers))])
        if np.allclose(new, centers):
            break
        centers = new
    return lab, centers


def classify(trials, keep=None):
    """Store each trial's mean primitives as t['hbar'] and classify the fundamental synergies.

    keep: the points of the cycle that H covers, if not all P (runs of h >= max/2 are then counted
    over the kept points in cyclic order, and peaks are placed at their points).
    Returns the peaks of all fundamental synergies and their class labels, the class centres
    (radians), cls {(trial, class): synergy}, the number of trial-class collisions and the trials
    with all four classes."""
    pts = np.arange(P) if keep is None else np.asarray(keep)
    fund = []
    for i, t in enumerate(trials):
        t['hbar'] = t['H'].mean(1)
        fund += [(i, s, int(pts[h.argmax()])) for s, h in enumerate(t['hbar']) if peak_runs(h) == 1]
    fi, fs, fp = map(np.array, zip(*fund))
    lab, centers = kmeans_circle(2 * np.pi * fp / P, 2 * np.pi * (np.arange(4) + 0.5) / 4)
    cls, dups = {}, 0
    for i, s, k in zip(fi, fs, lab):
        if (i, k) in cls:
            dups += 1
            if np.linalg.norm(trials[i]['hbar'][s]) <= np.linalg.norm(trials[i]['hbar'][cls[i, k]]):
                continue
        cls[i, k] = s
    complete = [i for i in range(len(trials)) if all((i, k) in cls for k in range(4))]
    return fp, lab, centers, cls, dups, complete


def targets(trials, cls):
    """Per class: the mean module and the mean primitive, each of unit norm, over the trials in
    which the class is a fundamental synergy."""
    out = []
    for k in range(4):
        mem = [(i, cls[i, k]) for i in range(len(trials)) if (i, k) in cls]
        mod = np.mean([trials[i]['W'][:, s] for i, s in mem], 0)
        h = np.mean([trials[i]['hbar'][s] for i, s in mem], 0)
        out.append((mod / np.linalg.norm(mod), h / np.linalg.norm(h)))
    return out


def independence(A):
    """Pairwise correlations, sigma_min/sigma_max and first-direction share of A (n, 4), centred and
    column-normalized."""
    C = A - A.mean(0)
    C = C / np.linalg.norm(C, axis=0)
    s = np.linalg.svd(C, compute_uv=False)
    return C.T @ C, float(s[-1] / s[0]), float(s[0] ** 2 / np.sum(s ** 2))


def share(D, X):
    """Share of the energy of the rows of D captured by least squares on the columns of X."""
    beta = np.linalg.lstsq(X, D.T, rcond=None)[0]
    return 1 - np.sum((D.T - X @ beta) ** 2) / np.sum(D ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/santuz2018')
    ap.add_argument('--out', default='results/santuz_precheck')
    ap.add_argument('--exclude', nargs='*', default=[], help='runner codes to leave out, e.g. P0015')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    trials, skipped = load(a.data, a.exclude)
    n = len(trials)
    rep, res = [], dict(n_trials=n, skipped=skipped, excluded=a.exclude)
    rep.append(f'Pre-check of the Santuz et al. (2018) synergies: {n} trials loaded, {len(skipped)} skipped '
               f'{skipped if skipped else ""}' + (f'; runners left out: {" ".join(a.exclude)}' if a.exclude else ''))

    # 1. Classification.
    n_syn = sum(len(t['H']) for t in trials)
    fp, lab, centers, cls, dups, complete = classify(trials)
    bounds = [to_points(np.angle(np.exp(1j * centers[k]) + np.exp(1j * centers[(k + 1) % 4]))) for k in range(4)]
    rep.append('\n1. CLASSIFICATION (points 0-99 stance, 100-199 swing)')
    rep.append(f'synergies {n_syn}: fundamental {len(fp)}, combined {n_syn - len(fp)}; '
               f'two fundamentals in one class in {dups} cases (larger kept)')
    rep.append(f'class boundaries (points): ' + ', '.join(f'{CLASSES[k]} | {CLASSES[(k + 1) % 4]} {bounds[k]:.0f}'
                                                         for k in range(4)))
    rep.append(f'trials with all four classes: {len(complete)} of {n}')
    classes = []
    for k in range(4):
        mem = [(i, cls[i, k]) for i in range(n) if (i, k) in cls]
        Wk = np.array([trials[i]['W'][:, s] for i, s in mem])
        hk = np.array([trials[i]['hbar'][s] for i, s in mem])
        mod = Wk.mean(0) / np.linalg.norm(Wk.mean(0))
        cos = Wk @ mod
        c = dict(name=CLASSES[k], n_trials=len(mem), center=to_points(centers[k]),
                 peak_sd_trials=circ_sd(hk.argmax(1)),
                 peak_sd_cycles=float(np.median([circ_sd(trials[i]['H'][s].argmax(1)) for i, s in mem])),
                 width=float(np.median((hk >= hk.max(1, keepdims=True) / 2).sum(1))),
                 module=dict(zip(MUSCLES, mod.round(3).tolist())),
                 cos_median=float(np.median(cos)), cos_q=np.percentile(cos, [25, 75]).round(3).tolist(),
                 W_q=np.percentile(Wk, [25, 50, 75], axis=0), h_q=np.percentile(hk, [25, 50, 75], axis=0))
        classes.append(c)
        top = ', '.join(f'{m} {w:.2f}' for m, w in sorted(c['module'].items(), key=lambda x: -x[1])[:5])
        rep.append(f'  {c["name"]:18s} in {c["n_trials"]:3d} trials, peak at {c["center"]:5.1f}; mean module: {top}; '
                   f'cosine of trial modules with it: median {c["cos_median"]:.2f} (IQR {c["cos_q"][0]:.2f}-'
                   f'{c["cos_q"][1]:.2f})')

    # 2. Energy budget.
    Y = np.array([t['Y'] for t in trials])
    G, T = Y.mean((0, 1)), Y.mean(1)
    runners = sorted({t['runner'] for t in trials})
    rid = np.array([runners.index(t['runner']) for t in trials])
    Pm = np.array([T[rid == j].mean(0) for j in range(len(runners))])
    ss = dict(total=np.sum(Y ** 2), mean=n * NC * np.sum(G ** 2),
              runners=sum(NC * np.sum(rid == j) * np.sum((Pm[j] - G) ** 2) for j in range(len(runners))),
              trials=NC * np.sum((T - Pm[rid]) ** 2), cycles=np.sum((Y - T[:, None]) ** 2))
    var = ss['total'] - ss['mean']
    peak1 = np.mean(Y.max((1, 3)) >= 0.999)
    res['energy'] = {k: float(v / ss['total']) for k, v in ss.items()}
    rep.append('\n2. ENERGY OF THE ENVELOPES (uncentred total = 1)')
    rep.append(f'grand mean {ss["mean"] / ss["total"]:.3f}; variation {var / ss["total"]:.3f}, of which between '
               f'runners {ss["runners"] / var:.2f}, between a runner\'s two trials {ss["trials"] / var:.2f}, cycle to '
               f'cycle {ss["cycles"] / var:.2f} (check: parts sum to {sum(v for k, v in ss.items() if k != "total") / ss["total"]:.4f})')
    rep.append(f'(each muscle reaches 1 within the 30 cycles in {peak1:.0%} of trial x muscle pairs: amplitudes are '
               f'scaled per muscle and trial, so differences in overall muscle amplitude between trials are '
               f'largely removed)')

    # 3-4. Amplitudes of the four classes.
    A = {i: np.array([trials[i]['H'][cls[i, k]].mean(1) for k in range(4)]).T for i in complete}
    Abar = np.array([A[i].mean(0) for i in complete])
    cv_within = np.median([A[i].std(0) / A[i].mean(0) for i in complete], axis=0)
    cv_across = Abar.std(0) / Abar.mean(0)
    rep.append('\n3. AMPLITUDE VARIATION (coefficient of variation; trials with all four classes)')
    for k in range(4):
        rep.append(f'  {CLASSES[k]:18s} cycle to cycle {cv_within[k]:.2f} (median over trials); across trials '
                   f'{cv_across[k]:.2f}')
    res['cv'] = dict(within=cv_within.tolist(), across=cv_across.tolist())
    within = [independence(A[i]) for i in complete]
    levels = dict(cycles_within_trials=(np.median([w[0] for w in within], 0), np.median([w[1] for w in within]),
                                        np.median([w[2] for w in within])),
                  trial_means=independence(Abar), pooled_cycles=independence(np.vstack([A[i] for i in complete])))
    rep.append('\n4. AMPLITUDE INDEPENDENCE (centred, column-normalized amplitudes of the four classes)')
    rep.append('   sigma_min/sigma_max: 0 = some combination never varies; first share: 1 = lockstep, 0.25 = independent')
    res['independence'] = {}
    for lv, (Cm, margin, first) in levels.items():
        pairs = ', '.join(f'{CLASSES[p][:5]}-{CLASSES[q][:5]} {Cm[p, q]:+.2f}' for p in range(4) for q in range(p + 1, 4))
        rep.append(f'  {lv:21s} sigma_min/sigma_max {margin:.2f}, first share {first:.2f}; correlations: {pairs}')
        res['independence'][lv] = dict(corr=np.asarray(Cm).round(3).tolist(), margin=margin, first_share=first)

    # 5. Amplitude-like variation.
    ssc = ssa = ssn = ssp = 0.0
    for t in trials:
        r = len(t['hbar'])
        D = (t['Y'] - t['Y'].mean(0)).reshape(NC, -1)
        X = np.einsum('js,sp->sjp', t['W'], t['hbar']).reshape(r, -1).T
        beta = np.linalg.lstsq(X, D.T, rcond=None)[0]
        ssc += np.sum(D ** 2)
        ssa += np.sum((D.T - X @ beta) ** 2)
        Hc = t['H'] - t['H'].mean(1, keepdims=True)
        ssn += np.sum((D - np.einsum('js,scp->cjp', t['W'], Hc).reshape(NC, -1)) ** 2)
        ssp += np.sum(np.linalg.svd(D, compute_uv=False)[r:] ** 2)
    Pk = np.array([np.mean([np.outer(trials[i]['W'][:, cls[i, k]], trials[i]['hbar'][cls[i, k]]) for i in complete], 0)
                   for k in range(4)])
    Xk = Pk.reshape(4, -1).T
    Db = (T - G).reshape(n, -1)
    Dp = (Y - G).reshape(n * NC, -1)
    ev_b = np.linalg.svd(Db, compute_uv=False) ** 2
    ev_p = np.linalg.eigvalsh(Dp.T @ Dp)[::-1]
    amp = dict(within_rescale_own=1 - ssa / ssc, within_nmf=1 - ssn / ssc, within_pca_r=1 - ssp / ssc,
               between_rescale_4=share(Db, Xk), between_pca4=float(ev_b[:4].sum() / ev_b.sum()),
               pooled_rescale_4=share(Dp, Xk), pooled_pca4=float(ev_p[:4].sum() / ev_p.sum()))
    res['amplitude_like'] = {k: float(v) for k, v in amp.items()}
    rep.append('\n5. HOW MUCH OF THE VARIATION IS AMPLITUDE-LIKE (share of centred energy captured)')
    rep.append(f'  cycle to cycle, within trials: rescaling the trial\'s own r synergies {amp["within_rescale_own"]:.2f}; '
               f'NMF (shapes may change) {amp["within_nmf"]:.2f}; best r patterns (PCA) {amp["within_pca_r"]:.2f}')
    rep.append(f'  across trial means: rescaling the four class-mean synergies {amp["between_rescale_4"]:.2f}; best 4 '
               f'patterns (PCA) {amp["between_pca4"]:.2f}')
    rep.append(f'  pooled cycles (all trials): rescaling the four class-mean synergies {amp["pooled_rescale_4"]:.2f}; '
               f'best 4 patterns (PCA) {amp["pooled_pca4"]:.2f}')

    # 6. Timing.
    rep.append('\n6. TIMING (points; 1 point = 0.5% of the normalized cycle)')
    for c in classes:
        rep.append(f'  {c["name"]:18s} burst width {c["width"]:5.1f}; peak spread cycle to cycle {c["peak_sd_cycles"]:4.1f} '
                   f'(median over trials), across trials {c["peak_sd_trials"]:4.1f}')

    res['classes'] = [{k: v for k, v in c.items() if k not in ('W_q', 'h_q')} for c in classes]
    res.update(n_synergies=n_syn, n_fundamental=len(fp), duplicates=dups, n_complete=len(complete),
               boundaries=bounds)
    with open(os.path.join(a.out, 'report.txt'), 'w') as fh:
        fh.write('\n'.join(rep) + '\n')
    with open(os.path.join(a.out, 'precheck.json'), 'w') as fh:
        json.dump(res, fh, indent=1)

    fig = plt.figure(figsize=(13, 15))
    gs = fig.add_gridspec(5, 2, height_ratios=[0.7, 1, 1, 1, 1], width_ratios=[1, 1.3])
    ax = fig.add_subplot(gs[0, :])
    for k in range(4):
        ax.hist(fp[lab == k], bins=np.arange(0, P + 4, 4), label=CLASSES[k])
    ax.axvline(100, color='k', lw=0.8)
    ax.set(xlabel='peak of the mean primitive (points; stance 0-99, swing 100-199)', ylabel='synergies',
           title='peaks of all fundamental synergies, coloured by class')
    ax.legend(fontsize=8)
    tp = np.arange(P)
    for k, c in enumerate(classes):
        ax = fig.add_subplot(gs[k + 1, 0])
        q = c['W_q']
        ax.bar(MUSCLES, q[1], yerr=[q[1] - q[0], q[2] - q[1]], capsize=2, color='C%d' % k)
        ax.set(ylabel='weight', title=f'{c["name"]}: module (median, IQR over {c["n_trials"]} trials)')
        ax = fig.add_subplot(gs[k + 1, 1])
        q = c['h_q']
        ax.fill_between(tp, q[0], q[2], alpha=0.3, color='C%d' % k)
        ax.plot(tp, q[1], color='C%d' % k)
        ax.axvline(100, color='k', lw=0.8)
        ax.set(xlabel='points (stance | swing)', title='mean primitive (median, IQR)')
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'paper_synergies.png'), dpi=110)
    print('\n'.join(rep))


if __name__ == '__main__':
    main()
