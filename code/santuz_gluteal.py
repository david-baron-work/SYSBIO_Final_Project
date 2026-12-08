"""Is the mid-swing gluteal spike in the running EMG muscle activity or artefact?

The gluteal component of the centred OLIFT fits (module ME, MA, FL, VM, VL; every R) has runner
scores that cluster by participant ID, and its curve dips in mid-swing, where the mean MA and ME
envelopes have a narrow spike (MA's exceeds its stance peak). This checks the raw EMG there.

Windows, in the normalized cycle of FILT_EMG (points 0-99 stance, 100-199 swing), mapped to raw
samples with each cycle's touchdown and stance time as SYNS.R does: stance burst 10-40, quiet 70-95,
mid-swing 135-155. First 30 cycles of each trial, as FILT_EMG.
Per runner and window (both trials):
  * HP RMS: RMS after the 4th-order 50 Hz high-pass of SYNS.R, for all 13 channels; spike index =
    mid-swing / quiet;
  * LF RMS: RMS in 1-20 Hz of the unfiltered signal (movement artefact lives there), same ratio;
  * ME-MA zero-lag correlation of the high-passed and of the 1-20 Hz signals (two muscles' motor
    units fire independently, so their high-passed EMG is nearly uncorrelated; one mechanical
    disturbance of both electrodes or cables is not);
  * median frequency of the high-passed signal (periodograms of the windows, averaged);
  * stereotypy of ME and MA: the unfiltered signal in 85 ms from each window's start (mean
    removed), coherent fraction ||mean over cycles||^2 / mean ||segment||^2. Motor-unit activity
    has random phase from cycle to cycle and averages out (fraction near 1/30); a repeating
    artefact does not;
  * timing: the peak of the mean MA envelope over mid-swing, as a fraction of the gait cycle
    (contralateral touchdown is near 0.5 for a symmetric gait).
Group comparisons: sub-studies (runs of consecutive IDs with the same speed protocol), and runners
in the top vs bottom third of the MA mid-swing / stance envelope peak ratio. Also the Spearman
correlation of the gluteal component's runner scores (centred R = 4, all runners) with the spike.
Figures: summary panels; raw traces of three cycles for the runners with the strongest and weakest
spike; and a grid of two cycles of raw and high-passed MA and ME for the runners ranked 1-8, 41-44
and 61-64 by the MA spike (visual check: a muscle burst is a dense interference pattern, an
artefact a brief stereotyped deflection with slow components).

  python santuz_gluteal.py [--data data/santuz2018] [--fits results/santuz_olift] [--out results/santuz_gluteal]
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
from santuz_precheck import MUSCLES, NC, P, load

FS = 1000
WIN = dict(stance=(10, 40), quiet=(70, 95), midswing=(135, 155))
ME, MA = MUSCLES.index('ME'), MUSCLES.index('MA')
SEG = 85                          # samples (ms) per segment for the coherent fraction


def point_time(td, st, nxt, p):
    """Time of normalized point p (0-199) in the cycle starting at td, stance st, next touchdown nxt."""
    return td + p / 99 * st if p < 100 else td + st + (p - 100) / 99 * (nxt - td - st)


def groups_of(meta, runners):
    """Sub-studies: runs of consecutive IDs with the same protocol (preferred speed, fixed <= 2.2 m/s,
    or one fixed speed)."""
    out, prev, g = [], None, -1
    for r in runners:
        m = meta[r]
        key = 'PR' if m['Type'] == 'PR' else ('FX <=2.2' if float(m['Speed']) <= 2.2 else f'FX {m["Speed"]}')
        if key != prev:
            g, prev = g + 1, key
        out.append((g, key))
    return out


def trial_windows(X, ct, hp, lf):
    """Per window: lists over cycles of HP RMS (13), LF RMS (13), ME-MA correlations and HP periodograms."""
    Xh = signal.sosfiltfilt(hp, X, axis=0)
    Xl = signal.sosfiltfilt(lf, X - X.mean(0), axis=0)
    res = {w: dict(hp=[], lf=[], c_hp=[], c_lf=[], psd=[], seg=[]) for w in WIN}
    for jj in range(min(NC, len(ct) - 1)):
        td, st, nxt = ct[jj, 0], ct[jj, 1], ct[jj + 1, 0]
        for w, (p0, p1) in WIN.items():
            i0, i1 = (int(round(point_time(td, st, nxt, p) * FS)) for p in (p0, p1))
            if i1 > len(X) or i1 - i0 < 8:
                continue
            h, l = Xh[i0:i1], Xl[i0:i1]
            res[w]['hp'].append(np.sqrt(np.mean(h ** 2, 0)))
            res[w]['lf'].append(np.sqrt(np.mean(l ** 2, 0)))
            res[w]['c_hp'].append(np.corrcoef(h[:, ME], h[:, MA])[0, 1])
            res[w]['c_lf'].append(np.corrcoef(l[:, ME], l[:, MA])[0, 1])
            f, pw = signal.periodogram(h[:, [ME, MA]], fs=FS, window='hann', nfft=256, axis=0)
            res[w]['psd'].append(pw)
            if i0 + SEG <= len(X):
                s = X[i0:i0 + SEG, [ME, MA]]
                res[w]['seg'].append(s - s.mean(0))
    return res, f


def coherent_fraction(segs):
    """||mean over cycles||^2 / mean ||segment||^2, per channel, of segments (cycles, samples, channels)."""
    S = np.asarray(segs)
    return np.sum(S.mean(0) ** 2, 0) / np.mean(np.sum(S ** 2, 1), 0)


def mdf(f, pw):
    c = np.cumsum(pw)
    return float(f[np.argmax(c >= c[-1] / 2)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/santuz2018')
    ap.add_argument('--fits', default='results/santuz_olift')
    ap.add_argument('--out', default='results/santuz_gluteal')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = participants(a.data)
    runners = sorted(meta)
    trials, _ = load(a.data)
    Yr = np.array([np.mean([t['Y'] for t in trials[2 * i:2 * i + 2]], axis=(0, 1)) for i in range(len(runners))])
    ratio = Yr[:, MA, 120:165].max(1) / Yr[:, MA, :60].max(1)
    hp = signal.butter(4, 50, 'highpass', fs=FS, output='sos')
    lf = signal.butter(4, [1, 20], 'bandpass', fs=FS, output='sos')

    per, peak_frac = [], []
    for r in runners:
        acc = {w: dict(hp=[], lf=[], c_hp=[], c_lf=[], psd=[], cf=[]) for w in WIN}
        fr = []
        for k in (1, 2):
            X = np.loadtxt(os.path.join(a.data, 'EMG', 'Raw', 'ASCII', f'RAW_EMG_{r}_0{k}.dat'), skiprows=1,
                           usecols=range(2, 15))
            ct = np.loadtxt(os.path.join(a.data, 'Gait cycle parameters', 'ASCII', f'CYCLE_TIMES_{r}_0{k}.dat'),
                            skiprows=1, usecols=(1, 2))
            res, f = trial_windows(X, ct, hp, lf)
            for w in WIN:
                for q in ('hp', 'lf', 'c_hp', 'c_lf', 'psd'):
                    acc[w][q] += res[w][q]
                acc[w]['cf'].append(coherent_fraction(res[w]['seg']))
            n = min(NC, len(ct) - 1)
            fr.append(np.mean((ct[1:n + 1, 0] - ct[:n, 0] - ct[:n, 1]) / (ct[1:n + 1, 0] - ct[:n, 0])))
        swing = 1 - np.mean(fr)
        pk = 120 + int(np.argmax(Yr[runners.index(r), MA, 120:165]))
        peak_frac.append(swing + (pk - 100) / 99 * (1 - swing))
        per.append({w: dict(hp=np.mean(v['hp'], 0), lf=np.mean(v['lf'], 0), c_hp=float(np.mean(v['c_hp'])),
                            c_lf=float(np.mean(v['c_lf'])), mdf=[mdf(f, np.mean(v['psd'], 0)[:, j]) for j in range(2)],
                            cf=np.mean(v['cf'], 0))
                    for w, v in acc.items()})
    peak_frac = np.array(peak_frac)
    hp_ratio = np.array([p['midswing']['hp'] / p['quiet']['hp'] for p in per])          # (runners, 13)
    lf_ratio = np.array([p['midswing']['lf'] / p['quiet']['lf'] for p in per])
    get = lambda w, q: np.array([p[w][q] for p in per])
    top, bot = ratio >= np.percentile(ratio, 200 / 3), ratio <= np.percentile(ratio, 100 / 3)
    grp = groups_of(meta, runners)
    gid = np.array([g for g, _ in grp])
    score = np.load(os.path.join(a.fits, 'centred_R4.npz'))['U'][:, 2].reshape(len(runners), 2 * NC).mean(1)

    rep, res = ['Mid-swing gluteal spike: raw EMG checks (windows in normalized points: '
                + ', '.join(f'{w} {p0}-{p1}' for w, (p0, p1) in WIN.items()) + ')'], {}
    rep.append(f'\nMA mid-swing / stance envelope peak ratio: median {np.median(ratio):.2f}; > 1 in {np.sum(ratio > 1)} '
               f'of {len(runners)} runners; mid-swing MA peak at {np.median(peak_frac):.2f} of the cycle (IQR '
               f'{np.percentile(peak_frac, 25):.2f}-{np.percentile(peak_frac, 75):.2f}; contralateral touchdown ~0.5)')
    rep.append('\n1. WHICH CHANNELS SPIKE (HP RMS mid-swing / quiet, median over runners; top third of MA ratio in brackets)')
    rep.append('   ' + ', '.join(f'{m} {np.median(hp_ratio[:, j]):.2f} ({np.median(hp_ratio[top, j]):.2f})'
                                  for j, m in enumerate(MUSCLES)))
    rep.append('   1-20 Hz RMS, same ratio: ' + ', '.join(f'{m} {np.median(lf_ratio[:, j]):.2f} ({np.median(lf_ratio[top, j]):.2f})'
                                                        for j, m in enumerate(MUSCLES)))
    res['hp_ratio'] = dict(zip(MUSCLES, np.median(hp_ratio, 0).round(3).tolist()))
    res['lf_ratio'] = dict(zip(MUSCLES, np.median(lf_ratio, 0).round(3).tolist()))
    rep.append('\n2. ME-MA SYNCHRONY (zero-lag correlation; median over runners: all | top third | bottom third)')
    res['corr'] = {}
    for q, lab in (('c_hp', 'high-passed'), ('c_lf', '1-20 Hz')):
        row = []
        for w in WIN:
            v = get(w, q)
            row.append(f'{w} {np.median(v):+.2f} | {np.median(v[top]):+.2f} | {np.median(v[bot]):+.2f}')
            res['corr'][f'{q}_{w}'] = [float(np.median(v)), float(np.median(v[top])), float(np.median(v[bot]))]
        pw_ = stats.wilcoxon(get('midswing', q), get('stance', q)).pvalue
        rep.append(f'   {lab}: ' + '; '.join(row) + f'; mid-swing vs stance Wilcoxon p {pw_:.1e}')
    rep.append('\n3. MEDIAN FREQUENCY of the high-passed signal (Hz, median over runners: all | top third)')
    for j, m in enumerate(('ME', 'MA')):
        rep.append(f'   {m}: ' + '; '.join(f'{w} {np.median([p[w]["mdf"][j] for p in per]):.0f} | '
                                          f'{np.median([per[i][w]["mdf"][j] for i in np.where(top)[0]]):.0f}' for w in WIN))
    rep.append('\n4. BY SUB-STUDY (runs of IDs with one speed protocol)')
    res['groups'] = []
    for g in np.unique(gid):
        idx = np.where(gid == g)[0]
        key = grp[idx[0]][1]
        d = dict(ids=f'P{int(runners[idx[0]][1:]):04d}-P{int(runners[idx[-1]][1:]):04d}', protocol=key, n=len(idx),
                 ma_ratio=float(np.median(ratio[idx])), hp_ratio_MA=float(np.median(hp_ratio[idx, MA])),
                 hp_ratio_ME=float(np.median(hp_ratio[idx, ME])), corr_hp_mid=float(np.median(get('midswing', 'c_hp')[idx])),
                 score=float(np.median(score[idx])))
        res['groups'].append(d)
        rep.append(f'   {d["ids"]} ({key}, n = {d["n"]}): MA envelope ratio {d["ma_ratio"]:.2f}; HP spike index MA '
                   f'{d["hp_ratio_MA"]:.2f}, ME {d["hp_ratio_ME"]:.2f}; ME-MA high-passed corr mid-swing '
                   f'{d["corr_hp_mid"]:+.2f}; gluteal score {d["score"]:+.3f}')
    kw = stats.kruskal(*[ratio[gid == g] for g in np.unique(gid)]).pvalue
    s1 = stats.spearmanr(score, hp_ratio[:, ME])
    s2 = stats.spearmanr(score, hp_ratio[:, MA])
    rep.append(f'   MA envelope ratio differs between sub-studies: Kruskal-Wallis p {kw:.1e}')
    rep.append(f'   gluteal component score vs spike index: ME rho {s1.statistic:+.2f} (p {s1.pvalue:.1e}), MA rho '
               f'{s2.statistic:+.2f} (p {s2.pvalue:.1e})')
    res.update(kruskal_p=float(kw), score_vs_spike=dict(ME=[float(s1.statistic), float(s1.pvalue)],
                                                         MA=[float(s2.statistic), float(s2.pvalue)]),
               peak_fraction=float(np.median(peak_frac)))

    cf = {w: np.array([p[w]['cf'] for p in per]) for w in ('stance', 'midswing')}         # (runners, [ME, MA])
    rep.append(f'\n5. STEREOTYPY (coherent fraction of the unfiltered {SEG} ms segments; random-phase EMG ~ 1/30)')
    for j, m in enumerate(('ME', 'MA')):
        rep.append(f'   {m}: stance median {np.median(cf["stance"][:, j]):.2f} (90th pct {np.percentile(cf["stance"][:, j], 90):.2f}); '
                   f'mid-swing median {np.median(cf["midswing"][:, j]):.2f} (90th pct {np.percentile(cf["midswing"][:, j], 90):.2f})')
    rep.append('   The stance windows (muscle bursts, plus touchdown transients and baseline movement) score high too, so')
    rep.append('   this does not separate artefact from muscle activity here; nor do sections 2-3. See raw_grid.png.')
    res['stereotypy'] = dict(median=dict(stance=np.median(cf['stance'], 0).tolist(),
                                         midswing=np.median(cf['midswing'], 0).tolist()))
    with open(os.path.join(a.out, 'report.txt'), 'w') as fh:
        fh.write('\n'.join(rep) + '\n')
    with open(os.path.join(a.out, 'gluteal.json'), 'w') as fh:
        json.dump(res, fh, indent=1)

    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    pn = np.array([int(r[1:]) for r in runners])
    ax[0, 0].scatter(pn, ratio, c=gid, cmap='tab10', s=14)
    ax[0, 0].axhline(1, color='k', lw=0.5)
    ax[0, 0].set(xlabel='participant', ylabel='MA mid-swing / stance peak', title='MA spike by runner (colour: sub-study)')
    tp = np.arange(P)
    for j, (m, ls) in enumerate((('MA', '-'), ('ME', '--'))):
        k = MUSCLES.index(m)
        ax[0, 1].plot(tp, Yr[top, k].mean(0), 'C3' + ls, label=f'{m} top third')
        ax[0, 1].plot(tp, Yr[bot, k].mean(0), 'C0' + ls, label=f'{m} bottom third')
    for w, (p0, p1) in WIN.items():
        ax[0, 1].axvspan(p0, p1, alpha=0.08, color='k')
    ax[0, 1].axvline(100, color='k', lw=0.8)
    ax[0, 1].set(xlabel='points (stance | swing)', title='mean envelopes (shaded: windows)')
    ax[0, 1].legend(fontsize=7)
    ax[0, 2].bar(np.arange(13) - 0.2, np.median(hp_ratio[top], 0), 0.4, color='C3', label='top third')
    ax[0, 2].bar(np.arange(13) + 0.2, np.median(hp_ratio[bot], 0), 0.4, color='C0', label='bottom third')
    ax[0, 2].set_xticks(np.arange(13), MUSCLES)
    ax[0, 2].axhline(1, color='k', lw=0.5)
    ax[0, 2].set(title='HP RMS mid-swing / quiet', yscale='log')
    ax[0, 2].legend(fontsize=7)
    for c_, (q, lab) in enumerate((('c_hp', 'high-passed'), ('c_lf', '1-20 Hz'))):
        data_ = [get(w, q) for w in WIN]
        ax[1, c_].boxplot(data_, tick_labels=list(WIN))
        ax[1, c_].axhline(0, color='k', lw=0.5)
        ax[1, c_].set(title=f'ME-MA zero-lag correlation, {lab}')
    ax[1, 2].scatter(hp_ratio[:, ME], score, c=gid, cmap='tab10', s=14)
    ax[1, 2].set(xscale='log', xlabel='ME HP spike index', ylabel='gluteal score (centred R = 4)',
                 title='component score vs ME spike')
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'gluteal.png'), dpi=100)
    plt.close(fig)

    show = [int(np.argmax(ratio)), int(np.argmin(ratio))]
    fig, ax = plt.subplots(len(show), 1, figsize=(16, 4.5 * len(show)), squeeze=False)
    for row, i in enumerate(show):
        r = runners[i]
        X = np.loadtxt(os.path.join(a.data, 'EMG', 'Raw', 'ASCII', f'RAW_EMG_{r}_01.dat'), skiprows=1, usecols=range(2, 15))
        ct = np.loadtxt(os.path.join(a.data, 'Gait cycle parameters', 'ASCII', f'CYCLE_TIMES_{r}_01.dat'),
                        skiprows=1, usecols=(1, 2))
        i0, i1 = int(ct[5, 0] * FS), int(ct[8, 0] * FS)
        t = np.arange(i0, i1) / FS
        off = 0
        for m in ('ME', 'MA', 'FL', 'SO'):
            x = X[i0:i1, MUSCLES.index(m)]
            x = x - x.mean()
            ax[row, 0].plot(t, x / (np.max(np.abs(x)) + 1e-12) + off, lw=0.6, label=m)
            ax[row, 0].text(t[0], off + 0.6, m, fontsize=9)
            off -= 2.2
        for jj in range(5, 8):
            td, st, nxt = ct[jj, 0], ct[jj, 1], ct[jj + 1, 0]
            ax[row, 0].axvline(td, color='k', lw=0.8)
            ax[row, 0].axvline(td + st, color='k', ls=':', lw=0.8)
            ax[row, 0].axvspan(point_time(td, st, nxt, 135), point_time(td, st, nxt, 155), alpha=0.15, color='C3')
        ax[row, 0].set(title=f'{r} trial 1, raw (each channel scaled to its max): MA ratio {ratio[i]:.2f}, mid-swing coherent '
                             f'fraction ME {cf["midswing"][i, 0]:.2f}, MA {cf["midswing"][i, 1]:.2f}; solid = touchdown, '
                             f'dotted = toe-off, shaded = mid-swing window', xlabel='s', yticks=[])
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'raw_traces.png'), dpi=100)
    plt.close(fig)

    order = np.argsort(ratio)[::-1]
    pick = list(order[:8]) + list(order[40:44]) + list(order[60:64])
    fig, ax = plt.subplots(8, 2, figsize=(18, 22))
    for n, i in enumerate(pick):
        r, a_ = runners[i], ax[n % 8, n // 8]
        X = np.loadtxt(os.path.join(a.data, 'EMG', 'Raw', 'ASCII', f'RAW_EMG_{r}_01.dat'), skiprows=1, usecols=range(2, 15))
        ct = np.loadtxt(os.path.join(a.data, 'Gait cycle parameters', 'ASCII', f'CYCLE_TIMES_{r}_01.dat'),
                        skiprows=1, usecols=(1, 2))
        i0, i1 = int(ct[10, 0] * FS), int(ct[12, 0] * FS)
        t = np.arange(i0, i1) / FS
        Xh = signal.sosfiltfilt(hp, X, axis=0)
        for k, (j, c) in enumerate(((MA, 'C1'), (ME, 'C0'))):
            x, h = X[i0:i1, j] - X[i0:i1, j].mean(), Xh[i0:i1, j]
            a_.plot(t, x / (np.max(np.abs(x)) + 1e-12) - 4.8 * k, c, lw=0.6)
            a_.plot(t, h / (np.max(np.abs(h)) + 1e-12) - 4.8 * k - 2.4, c, lw=0.5, alpha=0.8)
        for jj in (10, 11):
            td, st, nxt = ct[jj, 0], ct[jj, 1], ct[jj + 1, 0]
            a_.axvline(td, color='k', lw=0.7)
            a_.axvline(td + st, color='k', ls=':', lw=0.7)
            a_.axvspan(point_time(td, st, nxt, 135), point_time(td, st, nxt, 155), alpha=0.15, color='C3')
        a_.set(yticks=[0, -2.4, -4.8, -7.2], yticklabels=['MA raw', 'MA HP', 'ME raw', 'ME HP'])
        a_.set_title(f'{r}: MA mid-swing/stance ratio {ratio[i]:.2f} (rank {list(order).index(i) + 1})', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'raw_grid.png'), dpi=80)
    print('\n'.join(rep))


if __name__ == '__main__':
    main()
