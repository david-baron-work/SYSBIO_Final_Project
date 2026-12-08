"""Remove the mid-swing jolt from the gluteal EMG (ME, MA) stride by stride, and validate the removal.

Pipeline port (syns_envelopes): SYNS.R exactly. Each trial is cut at the 31st touchdown; R's
filtfilt (zero initial conditions, zero padding at the end) applies the 4th-order 50 Hz high-pass,
then full-wave rectification and the 20 Hz low-pass; each muscle is scaled to its maximum over the
cut trial; each cycle is resampled to 200 points (100 stance, 100 swing), values above 1 set to 1,
and the cycles are stored last-first, as FILT_EMG and SYNS_H store them. Checked against FILT_EMG.

Per stride and channel (ME, MA), windows in normalized points: mid-swing 125-165, stance 10-40.
  1. Cutoff sweep: envelopes (high-pass c Hz, rectify, 20 Hz low-pass) for c = 20, 50, 100, 150,
     200 Hz; per runner, the median over strides of peak(mid-swing) / peak(stance). A jolt's ratio
     collapses as c rises (its energy is at low frequencies); a burst's holds.
  2. Shape, on each window: one-sidedness |sum x| / sum |x| of the unfiltered signal minus its
     mean over the 20 ms before the window; zero crossings of the 20 Hz high-passed signal per
     10 ms; duration, the ms of the 50 Hz envelope at or above half its window maximum; spectral
     index SI = peak of the 200 Hz envelope / peak of the 50 Hz envelope. A mid-swing window is
     jolt-like when SI is below the 5th percentile of stance windows (taken as muscle bursts) and
     either one-sidedness is above their 95th percentile or duration below their 5th.
  3. Template: the strides of a trial aligned on the largest |20 Hz high-passed| sample in the
     mid-swing window; the signed unfiltered segments (30 ms before to 90 ms after, minus the
     mean of the 20 ms before) averaged. Coherent fraction ||mean||^2 / mean ||segment||^2.
  4. Subtraction: each stride's segment minus its least-squares multiple of the template
     (tapered over 10 ms at both ends); then the SYNS.R pipeline on the cleaned signal. Strides
     whose mid-swing window is still jolt-like are flagged, for their window to be left out.
Validation:
  * injection: P0133's MA template, scaled to P0070's MA stance level (ratio of high-passed stance
    RMS), added to P0070's MA trial 1 in every mid-swing window, and separately on every stance
    burst (with the template step run on the stance window); the cleaning should remove the jolt
    and keep the burst;
  * control: the template step run on the stance windows of every trial without injection, to
    see how much muscle activity it removes;
  * after cleaning: MA and ME mid-swing / stance peak ratios of the mean envelope (points 120-165
    vs 0-60, as in santuz_gluteal.py), by sub-study and in particular the two 3.0 m/s sub-studies;
    the share of trials whose MA scale (maximum) lies in mid-swing; the 16 runners of
    santuz_gluteal.py's raw_grid.png, before and after.
Saves results/santuz_jolt/cleaned.npz: Y (trials, 30, 13, 200, last-first like FILT_EMG) of the port
before and after cleaning, the stride flags (chronological strides) and the trial names.

  python santuz_jolt.py [--data data/santuz2018] [--out results/santuz_jolt]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal, stats

from santuz_component import participants
from santuz_gluteal import groups_of, point_time
from santuz_precheck import MUSCLES, NC, P, load

FS = 1000
CUTS = (20, 50, 100, 150, 200)
MID, STANCE = (125, 165), (10, 40)
PRE, POST, BASE, TAPER = 30, 90, 20, 10                  # ms
CH = {'ME': MUSCLES.index('ME'), 'MA': MUSCLES.index('MA')}
HP_BA, LP_BA = signal.butter(4, 50 / (FS / 2), 'high'), signal.butter(4, 20 / (FS / 2), 'low')
SOS = {c: signal.butter(4, c, 'highpass', fs=FS, output='sos') for c in CUTS}
LP = signal.butter(4, 20, 'lowpass', fs=FS, output='sos')
TAP = signal.windows.tukey(PRE + POST, 2 * TAPER / (PRE + POST))


def r_filtfilt(ba, x):
    """R signal::filtfilt: zero initial conditions, zero padding at the end."""
    b, a = ba
    pad = 2 * max(len(a), len(b))
    y = signal.lfilter(b, a, np.concatenate([x, np.zeros((pad,) + x.shape[1:])]), axis=0)
    return signal.lfilter(b, a, y[::-1], axis=0)[::-1][:len(x)]


def read(data, name):
    X = np.loadtxt(os.path.join(data, 'EMG', 'Raw', 'ASCII', f'RAW_EMG_{name}.dat'), skiprows=1, usecols=range(2, 15))
    ct = np.loadtxt(os.path.join(data, 'Gait cycle parameters', 'ASCII', f'CYCLE_TIMES_{name}.dat'), skiprows=1,
                    usecols=(1, 2))
    n = int(np.sum(np.arange(len(X)) / FS <= ct[NC, 0])) if len(ct) > NC else len(X)
    return X[:n], ct


def syns_envelopes(X, ct):
    """FILT_EMG of the cut trial X: (cycles last-first, 13, 200), and each muscle's scale position."""
    E = r_filtfilt(LP_BA, np.abs(r_filtfilt(HP_BA, X)))
    E[E < 0] = 0
    E[E == 0] = E[E > 0].min()
    imax = E.argmax(0)
    E = E / E.max(0)
    out = []
    for jj in range(min(NC, len(ct) - 1)):
        td, st = ct[jj]
        nx = ct[jj + 1, 0]
        segs = [E[int(round(td * FS)):int(round((td + st) * FS)) + 1],
                E[int(np.floor((td + st) * FS)):int(np.floor(nx * FS)) + 1]]
        out.append(np.concatenate([np.column_stack([np.interp(np.linspace(0, len(s) - 1, P // 2), np.arange(len(s)), s[:, j])
                                                    for j in range(13)]) for s in segs]))
    return np.minimum(np.array(out), 1).transpose(0, 2, 1)[::-1], imax


def windows(ct, n, w):
    out = []
    for jj in range(min(NC, len(ct) - 1)):
        td, st, nx = ct[jj, 0], ct[jj, 1], ct[jj + 1, 0]
        i0, i1 = (int(round(point_time(td, st, nx, p) * FS)) for p in w)
        out.append((i0, min(i1, n)))
    return out


def env(x, c):
    return signal.sosfiltfilt(LP, np.abs(signal.sosfiltfilt(SOS[c], x)))


def metrics(x, wins):
    """Per window list: peaks of the envelopes at each cutoff, SI, one-sidedness, zero crossings, duration."""
    E = {c: env(x, c) for c in CUTS}
    h20 = signal.sosfiltfilt(SOS[20], x)
    out = {}
    for w, lst in wins.items():
        m = dict(peak={c: [] for c in CUTS}, SI=[], OS=[], ZC=[], D=[])
        for i0, i1 in lst:
            for c in CUTS:
                m['peak'][c].append(E[c][i0:i1].max())
            m['SI'].append(E[200][i0:i1].max() / E[50][i0:i1].max())
            seg = x[i0:i1] - x[max(0, i0 - BASE):i0].mean()
            m['OS'].append(abs(seg.sum()) / np.abs(seg).sum())
            m['ZC'].append(np.sum(np.diff(np.sign(h20[i0:i1])) != 0) / ((i1 - i0) / 10))
            e = E[50][i0:i1]
            m['D'].append(int(np.sum(e >= e.max() / 2)))
        out[w] = {k: (np.array(v) if k != 'peak' else {c: np.array(u) for c, u in v.items()}) for k, v in m.items()}
    return out


def template_clean(x, wins):
    """Align the windows on the largest |20 Hz high-passed| sample, average the signed segments,
    subtract each window's least-squares multiple of the tapered template."""
    h20 = signal.sosfiltfilt(SOS[20], x)
    segs, pos = [], []
    for i0, i1 in wins:
        a = i0 + int(np.argmax(np.abs(h20[i0:i1]))) - PRE
        if a - BASE < 0 or a + PRE + POST > len(x):
            continue
        segs.append(x[a:a + PRE + POST] - x[a - BASE:a].mean())
        pos.append(a)
    S = np.array(segs)
    T = S.mean(0) * TAP
    cf = float(np.sum(S.mean(0) ** 2) / np.mean(np.sum(S ** 2, 1)))
    xc = x.copy()
    for s, a in zip(S, pos):
        xc[a:a + PRE + POST] -= (s @ T) / (T @ T) * T
    return xc, T, cf, pos


def jolt_like(m, th):
    return (m['SI'] < th['SI']) & ((m['OS'] > th['OS']) | (m['D'] < th['D']))


def ratio(Y, j):
    """Mid-swing / stance peak of the mean envelope (points 120-165 vs 0-60), as santuz_gluteal.py."""
    mc = Y[:, j].mean(0)
    return mc[120:165].max() / mc[:60].max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/santuz2018')
    ap.add_argument('--out', default='results/santuz_jolt')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    trials, _ = load(a.data)
    names = [t['name'] for t in trials]
    meta = participants(a.data)
    runners = sorted(meta)
    rep, res = [], {}

    # Port check.
    dev = []
    for t in trials[::15]:
        X, ct = read(a.data, t['name'])
        Yp, _ = syns_envelopes(X, ct)
        dev.append((np.corrcoef(Yp.ravel(), t['Y'].ravel())[0, 1], np.abs(Yp - t['Y']).max()))
    rep.append(f'SYNS.R port vs FILT_EMG ({len(dev)} trials): correlation min {min(d[0] for d in dev):.6f}, '
               f'max |difference| {max(d[1] for d in dev):.3f}')

    # Pass 1: stance thresholds.
    st = {k: {q: [] for q in ('SI', 'OS', 'D')} for k in CH}
    for name in names:
        X, ct = read(a.data, name)
        w = windows(ct, len(X), STANCE)
        for k, j in CH.items():
            m = metrics(X[:, j], {'stance': w})['stance']
            for q in st[k]:
                st[k][q] += list(m[q])
    th = {k: dict(SI=np.percentile(st[k]['SI'], 5), OS=np.percentile(st[k]['OS'], 95), D=np.percentile(st[k]['D'], 5))
          for k in CH}
    rep.append('thresholds from stance windows (5th pct SI, 95th pct one-sidedness, 5th pct duration ms): '
               + '; '.join(f'{k} {v["SI"]:.3f}, {v["OS"]:.3f}, {v["D"]:.0f}' for k, v in th.items()))

    # Pass 2: per trial, before and after.
    Ybef, Yaft, flags, sweep, shape, cfs, ctrl, scale = [], [], [], [], [], [], [], []
    for name in names:
        X, ct = read(a.data, name)
        wm, ws = windows(ct, len(X), MID), windows(ct, len(X), STANCE)
        Xc = X.copy()
        fl, sw, sh, cf, cr = [], {}, {}, {}, {}
        for k, j in CH.items():
            mb = metrics(X[:, j], {'mid': wm, 'stance': ws})
            xc, T, cf[k], _ = template_clean(X[:, j], wm)
            Xc[:, j] = xc
            ma = metrics(xc, {'mid': wm, 'stance': ws})
            fl.append(jolt_like(ma['mid'], th[k]))
            sw[k] = {when: [float(np.median(m['mid']['peak'][c] / m['stance']['peak'][c])) for c in CUTS]
                     for when, m in (('before', mb), ('after', ma))}
            sh[k] = {when: {q: float(np.median(m['mid'][q])) for q in ('OS', 'ZC', 'D')}
                     | {f'stance_{q}': float(np.median(m['stance'][q])) for q in ('OS', 'ZC', 'D')}
                     | dict(jolt=float(np.mean(jolt_like(m['mid'], th[k]))))
                     for when, m in (('before', mb), ('after', ma))}
            xs, _, _, _ = template_clean(X[:, j], ws)                          # control: stance windows
            e0, e1 = env(X[:, j], 50), env(xs, 50)
            cr[k] = float(np.median([e1[i0:i1].max() / e0[i0:i1].max() for i0, i1 in ws]))
        Yb, ib = syns_envelopes(X, ct)
        Ya, ia = syns_envelopes(Xc, ct)
        mids = windows(ct, len(X), (120, 165))
        scale.append({k: [any(i0 <= i[j] < i1 for i0, i1 in mids) for i in (ib, ia)] for k, j in CH.items()}
                     | dict(edge=[float(np.mean((ib < ct[0, 0] * FS) | (ib > len(X) - 60)))]))
        Ybef.append(Yb.astype(np.float32))
        Yaft.append(Ya.astype(np.float32))
        flags.append(np.array(fl).T)
        sweep.append(sw)
        shape.append(sh)
        cfs.append(cf)
        ctrl.append(cr)
    Ybef, Yaft = np.array(Ybef), np.array(Yaft)
    np.savez_compressed(os.path.join(a.out, 'cleaned.npz'), Y_before=Ybef, Y_after=Yaft,
                        flags=np.array([f[:NC] if len(f) >= NC else np.pad(f, ((0, NC - len(f)), (0, 0))) for f in flags]),
                        names=np.array(names), channels=np.array(list(CH)))

    # 1. Cutoff sweep (per runner: mean of its two trials).
    rep.append('\n1. CUTOFF SWEEP: mid-swing / stance peak ratio, median over strides, median over runners')
    rep.append('   cutoff Hz: ' + '  '.join(f'{c:>5d}' for c in CUTS))
    res['sweep'] = {}
    for k in CH:
        for when in ('before', 'after'):
            r = np.array([[np.mean([sweep[2 * i + d][k][when][q] for d in (0, 1)]) for q in range(len(CUTS))]
                          for i in range(len(runners))])
            res['sweep'][f'{k}_{when}'] = np.median(r, 0).tolist()
            coll = r[:, -1] / r[:, 1]
            rep.append(f'   {k} {when:6s}: ' + '  '.join(f'{v:5.2f}' for v in np.median(r, 0))
                       + f'   ratio at 200 / at 50 Hz: median {np.median(coll):.2f}; < 0.5 in {np.sum(coll < 0.5)} runners')

    # 2. Shape.
    rep.append('\n2. SHAPE (medians over trials): mid-swing [stance] one-sidedness, zero crossings per 10 ms, duration ms; '
               'share of strides jolt-like')
    for k in CH:
        for when in ('before', 'after'):
            g = lambda q: np.median([s[k][when][q] for s in shape])
            rep.append(f'   {k} {when:6s}: OS {g("OS"):.2f} [{g("stance_OS"):.2f}], ZC {g("ZC"):.1f} [{g("stance_ZC"):.1f}], '
                       f'D {g("D"):.0f} [{g("stance_D"):.0f}]; jolt-like strides {np.mean([s[k][when]["jolt"] for s in shape]):.0%}')
    rep.append(f'   flagged after cleaning (window to leave out): ME {np.mean([f[:, 0].mean() for f in flags]):.1%}, '
               f'MA {np.mean([f[:, 1].mean() for f in flags]):.1%} of strides; either '
               f'{np.mean([f.any(1).mean() for f in flags]):.1%}')

    # 3. Template and control.
    rep.append('\n3. TEMPLATE: coherent fraction of the aligned signed segments (median over trials)')
    for k in CH:
        rep.append(f'   {k}: mid-swing {np.median([c[k] for c in cfs]):.2f}')
    rep.append('   control, the template step on stance windows without injection: stance envelope peak kept '
               + ', '.join(f'{k} {np.median([c[k] for c in ctrl]):.1%} (5th pct {np.percentile([c[k] for c in ctrl], 5):.1%})'
                           for k in CH))
    res['control_stance_kept'] = {k: float(np.median([c[k] for c in ctrl])) for k in CH}

    # 4. Injection test.
    i133, i070 = names.index('P0133_01'), names.index('P0070_01')
    X1, c1 = read(a.data, 'P0133_01')
    X0, c0 = read(a.data, 'P0070_01')
    j = CH['MA']
    _, T133, _, pos133 = template_clean(X1[:, j], windows(c1, len(X1), MID))
    hp50 = lambda x, ws: np.sqrt(np.mean(np.concatenate([signal.sosfiltfilt(SOS[50], x)[i0:i1] for i0, i1 in ws]) ** 2))
    g = hp50(X0[:, j], windows(c0, len(X0), STANCE)) / hp50(X1[:, j], windows(c1, len(X1), STANCE))
    off = np.median([p - i0 + PRE for p, (i0, _) in zip(pos133, windows(c1, len(X1), MID))]) / np.median(
        [i1 - i0 for i0, i1 in windows(c1, len(X1), MID)])
    rng = np.random.default_rng(0)
    rows = []
    for where, w in (('mid-swing', MID), ('stance', STANCE)):
        ws = windows(c0, len(X0), w)
        xi = X0[:, j].copy()
        for i0, i1 in ws:
            k0 = i0 + int(off * (i1 - i0)) - PRE + int(rng.integers(-5, 6))
            if 0 <= k0 and k0 + PRE + POST <= len(xi):
                xi[k0:k0 + PRE + POST] += g * T133
        xc, _, _, _ = template_clean(xi, ws)
        Ys = {}
        for lab, x in (('original', X0[:, j]), ('injected', xi), ('cleaned', xc)):
            Xt = X0.copy()
            Xt[:, j] = x
            Ys[lab] = syns_envelopes(Xt, c0)[0][:, j].mean(0)
        sl = slice(120, 165) if where == 'mid-swing' else slice(0, 60)
        o = Ys['original']
        rows.append(dict(where=where, peak={k: float(v[sl].max()) for k, v in Ys.items()},
                         corr_cleaned_original=float(np.corrcoef(Ys['cleaned'], o)[0, 1]),
                         corr_injected_original=float(np.corrcoef(Ys['injected'], o)[0, 1]), curves={k: v.tolist() for k, v in Ys.items()}))
    rep.append(f'\n4. INJECTION: P0133 MA template (scale {g:.2f}) into P0070 MA trial 1 (mean envelope; peak in the window)')
    for r in rows:
        rep.append(f'   {r["where"]:9s}: peak original {r["peak"]["original"]:.3f}, injected {r["peak"]["injected"]:.3f}, cleaned '
                   f'{r["peak"]["cleaned"]:.3f}; whole-cycle correlation with the original: injected '
                   f'{r["corr_injected_original"]:.3f}, cleaned {r["corr_cleaned_original"]:.3f}')
    res['injection'] = [{k: v for k, v in r.items() if k != 'curves'} for r in rows]

    # 5. After cleaning.
    gid = np.array([g_ for g_, _ in groups_of(meta, runners)])
    gkey = [k_ for _, k_ in groups_of(meta, runners)]
    rep.append('\n5. AFTER CLEANING (mean envelopes per runner, both trials)')
    res['ratio'] = {}
    for k, jj in CH.items():
        rb = np.array([ratio(np.concatenate([Ybef[2 * i], Ybef[2 * i + 1]]), jj) for i in range(len(runners))])
        ra = np.array([ratio(np.concatenate([Yaft[2 * i], Yaft[2 * i + 1]]), jj) for i in range(len(runners))])
        res['ratio'][k] = dict(before=rb.tolist(), after=ra.tolist())
        rep.append(f'   {k} mid-swing / stance peak: median {np.median(rb):.2f} -> {np.median(ra):.2f}; > 1 in {np.sum(rb > 1)} -> '
                   f'{np.sum(ra > 1)} of {len(runners)} runners; > 0.25 (a visible mid-swing burst) in {np.sum(rb > 0.25)} -> {np.sum(ra > 0.25)}')
        for g_ in np.unique(gid):
            idx = gid == g_
            ids = f'P{int(runners[np.where(idx)[0][0]][1:]):04d}-P{int(runners[np.where(idx)[0][-1]][1:]):04d}'
            rep.append(f'      {ids} ({gkey[np.where(idx)[0][0]]}, n = {idx.sum()}): {np.median(rb[idx]):.2f} -> {np.median(ra[idx]):.2f}')
        a_, b_ = [np.where(gid == g_)[0] for g_ in np.unique(gid) if gkey[np.where(gid == g_)[0][0]] == 'FX 3.0']
        pb, pa = stats.mannwhitneyu(rb[a_], rb[b_]).pvalue, stats.mannwhitneyu(ra[a_], ra[b_]).pvalue
        rep.append(f'      the two 3.0 m/s sub-studies: {np.median(rb[a_]):.2f} vs {np.median(rb[b_]):.2f} (p {pb:.1e}) -> '
                   f'{np.median(ra[a_]):.2f} vs {np.median(ra[b_]):.2f} (p {pa:.1e})')
        sb, sa = np.mean([s[k][0] for s in scale]), np.mean([s[k][1] for s in scale])
        rep.append(f'   {k} scale (trial maximum) inside a mid-swing window: {sb:.0%} -> {sa:.0%} of trials')
    rep.append(f'   (any muscle: scale in the lead-in before the first touchdown or the last 60 ms of the cut trial, '
               f'where R\'s filtfilt has start-up and end transients: {np.mean([s["edge"][0] for s in scale]):.0%} of trial x muscle)')

    with open(os.path.join(a.out, 'report.txt'), 'w') as fh:
        fh.write('\n'.join(rep) + '\n')
    with open(os.path.join(a.out, 'jolt.json'), 'w') as fh:
        json.dump(res, fh, indent=1)

    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    for c_, k in enumerate(CH):
        for when, ls in (('before', '-'), ('after', '--')):
            ax[0, c_].plot(CUTS, res['sweep'][f'{k}_{when}'], 'o' + ls, label=when)
        ax[0, c_].set(xlabel='high-pass cutoff (Hz)', ylabel='mid-swing / stance peak', title=f'{k}: cutoff sweep (median runner)')
        ax[0, c_].legend(fontsize=8)
        tp = np.arange(P)
        jj = CH[k]
        ax[1, c_].plot(tp, np.median(Ybef[:, :, jj].mean(1), 0), label='before')
        ax[1, c_].plot(tp, np.median(Yaft[:, :, jj].mean(1), 0), '--', label='after')
        ax[1, c_].axvspan(*MID, color='k', alpha=0.08)
        ax[1, c_].axvline(100, color='k', lw=0.8)
        ax[1, c_].set(xlabel='points (stance | swing)', title=f'{k}: median mean envelope')
        ax[1, c_].legend(fontsize=8)
    for r, ls in zip(rows, ('-', ':')):
        for lab, col in (('original', 'k'), ('injected', 'C3'), ('cleaned', 'C2')):
            ax[0, 2].plot(np.arange(P), r['curves'][lab], color=col, ls=ls, lw=1, label=f'{r["where"]} {lab}')
    ax[0, 2].set(title='injection into P0070 MA (solid: mid-swing, dotted: stance)', xlabel='points')
    ax[0, 2].legend(fontsize=6)
    rb, ra = np.array(res['ratio']['MA']['before']), np.array(res['ratio']['MA']['after'])
    pn = np.array([int(r[1:]) for r in runners])
    ax[1, 2].scatter(pn, rb, s=10, c='C3', label='before')
    ax[1, 2].scatter(pn, ra, s=10, c='C2', label='after')
    ax[1, 2].axhline(1, color='k', lw=0.5)
    ax[1, 2].set(xlabel='participant', ylabel='MA mid-swing / stance', title='MA ratio by runner', yscale='log')
    ax[1, 2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'jolt.png'), dpi=100)
    plt.close(fig)

    order = np.argsort(np.array(res['ratio']['MA']['before']))[::-1]
    pick = list(order[:8]) + list(order[40:44]) + list(order[60:64])
    fig, ax = plt.subplots(8, 2, figsize=(18, 22))
    for n_, i in enumerate(pick):
        r, a_ = runners[i], ax[n_ % 8, n_ // 8]
        X, ct = read(a.data, f'{r}_01')
        jj = CH['MA']
        xc, _, _, _ = template_clean(X[:, jj], windows(ct, len(X), MID))
        i0, i1 = int(ct[10, 0] * FS), int(ct[12, 0] * FS)
        t = np.arange(i0, i1) / FS
        for k_, (x, col) in enumerate(((X[:, jj], 'C3'), (xc, 'C2'))):
            y = x[i0:i1] - x[i0:i1].mean()
            h = signal.sosfiltfilt(SOS[50], x)[i0:i1]
            sc = np.max(np.abs(X[i0:i1, jj] - X[i0:i1, jj].mean())) + 1e-12
            sh_ = np.max(np.abs(signal.sosfiltfilt(SOS[50], X[:, jj])[i0:i1])) + 1e-12
            a_.plot(t, y / sc - 2.4 * k_, col, lw=0.6)
            a_.plot(t, h / sh_ - 4.8 - 2.4 * k_, col, lw=0.5)
        for jj2 in (10, 11):
            td, st_, nx = ct[jj2, 0], ct[jj2, 1], ct[jj2 + 1, 0]
            a_.axvline(td, color='k', lw=0.7)
            a_.axvline(td + st_, color='k', ls=':', lw=0.7)
            a_.axvspan(point_time(td, st_, nx, MID[0]), point_time(td, st_, nx, MID[1]), alpha=0.12, color='k')
        a_.set(yticks=[0, -2.4, -4.8, -7.2], yticklabels=['MA raw before', 'MA raw after', 'HP before', 'HP after'])
        a_.set_title(f'{r}: MA ratio {res["ratio"]["MA"]["before"][i]:.2f} -> {res["ratio"]["MA"]["after"][i]:.2f}', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'raw_grid_before_after.png'), dpi=80)
    print('\n'.join(rep))


if __name__ == '__main__':
    main()
