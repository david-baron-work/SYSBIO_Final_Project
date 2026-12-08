"""What is the peroneus longus vs semitendinosus component of the centred OLIFT fits (santuz_olift.py)?

The first component of the centred fits (R = 3, 4, 5; module PL +0.71, ST -0.54 at R = 4) has
runner-mean scores (u_1 averaged over a runner's 60 cycles) with a separate low cluster: the block
P0015-P0032. These are the only runners at a fixed 2.0 (women) or 2.2 m/s (men), and the runners
without a strike index, so a foot-strike test cannot reach them. The question becomes whether the
block differs physiologically or in its recording.

Score: u_1 of centred_R4.npz (sign: PL weight positive), averaged per trial and per runner.
Block: Type FX and speed <= 2.2 m/s in participants_data.dat (defined from the metadata, not the scores).
Tests:
  A. scores: block vs the rest (Mann-Whitney, AUC), skewness with and without the block, trial 1 vs
     trial 2 agreement, the two slow runners outside the block (P0013, P0014), and the cosine of the
     component's pattern v_1 phi_1^T with the block-minus-rest difference of the mean envelopes;
  B. covariates among the other 117 runners: Spearman with strike index (also partial, controlling
     for speed), speed, age, height and mass; sex (Mann-Whitney); OLS on all of them; non-rearfoot
     strikers (strike index >= 0.333) against the lowest 20% of scores (Fisher);
  C. envelopes: per muscle, the share of the block-minus-rest difference of the mean envelopes;
     centre of activity (CoA, circular) and FWHM (points above half the range) of PL and ST per
     runner, block vs rest, and their Spearman correlation with the score among the rest;
  D. gait timing (cycle times): contact time, cycle duration and duty factor, block vs rest, and
     their Spearman correlation with the score among the rest;
  E. raw signals (4th-order 50 Hz high-pass, as SYNS.R): per channel, RMS (gain and electrode
     contact) and median frequency (Welch); zero-lag correlation of channel pairs: TA-PL (crosstalk
     candidate), PL-GL and GM-GL (neighbours: positive controls), TA-ST (distant: negative control);
     block vs rest (Mann-Whitney on runner means);
  F. channel identity: the cosine of each block channel's mean envelope with every rest channel's
     mean envelope (does a labelled channel look like its own muscle or another one?), and the
     number of runners whose PL envelope peaks in swing.

  python santuz_component.py [--data data/santuz2018] [--fits results/santuz_olift] [--out results/santuz_component]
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
from scipy import signal, stats

from santuz_precheck import MUSCLES, NC, P, load

PAIRS = [('TA', 'PL'), ('PL', 'GL'), ('GM', 'GL'), ('TA', 'ST')]
FS = 1000


def participants(data):
    rows = [l.split('\t') for l in open(os.path.join(data, 'participants_data.dat')).read().strip().splitlines()]
    return {r[0]: dict(zip(rows[0][1:], r[1:])) for r in rows[1:]}


def coa_fwhm(h):
    """Centre of activity (points, circular) and FWHM (points at or above half the range) of a curve."""
    th = 2 * np.pi * np.arange(P) / P
    g = h - h.min()
    return float((np.angle(np.sum(g * np.exp(1j * th))) % (2 * np.pi)) * P / (2 * np.pi)), int(np.sum(g >= g.max() / 2))


def centred_phase(x):
    """Circular positions (points) as signed offsets from their circular mean, for linear tests."""
    th = 2 * np.pi * np.asarray(x) / P
    return np.angle(np.exp(1j * (th - np.angle(np.mean(np.exp(1j * th)))))) * P / (2 * np.pi)


def mw(x, y):
    """Mann-Whitney p and AUC = P(x > y)."""
    r = stats.mannwhitneyu(x, y)
    return float(r.pvalue), float(r.statistic / (len(x) * len(y)))


def raw_metrics(f, ba):
    X = np.loadtxt(f, skiprows=1, usecols=range(2, 15))
    if not np.all(np.isfinite(X)):
        return None
    Xf = signal.filtfilt(*ba, X, axis=0)
    fr, pw = signal.welch(Xf, fs=FS, nperseg=1024, axis=0)
    cum = np.cumsum(pw, 0)
    C = np.corrcoef(Xf.T)
    return dict(rms=np.sqrt(np.mean(Xf ** 2, 0)), mdf=fr[np.argmax(cum >= cum[-1] / 2, axis=0)],
                corr={f'{p}-{q}': C[MUSCLES.index(p), MUSCLES.index(q)] for p, q in PAIRS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/santuz2018')
    ap.add_argument('--fits', default='results/santuz_olift')
    ap.add_argument('--out', default='results/santuz_component')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = participants(a.data)
    trials, _ = load(a.data)
    names = [t['name'] for t in trials]
    runners = sorted(meta)
    assert names == [f'{r}_0{k}' for r in runners for k in (1, 2)]
    fit = np.load(os.path.join(a.fits, 'centred_R4.npz'))
    tm = fit['U'][:, 0].reshape(len(trials), NC).mean(1)
    score = tm.reshape(len(runners), 2).mean(1)
    block = np.array([meta[r]['Type'] == 'FX' and float(meta[r]['Speed']) <= 2.2 for r in runners])
    rest = ~block
    num = lambda key: np.array([float(meta[r][key]) if meta[r][key] not in ('n.a.', 'NA', '') else np.nan for r in runners])
    speed, age, height, mass, si = num('Speed'), num('Age'), num('Height'), num('Mass'), num('SI')
    male = np.array([meta[r]['Sex'] == 'M' for r in runners])
    rep, res = [], {}

    # A. Scores.
    p, auc = mw(score[block], score[rest])
    Yr = np.array([np.mean([t['Y'] for t in trials[2 * i:2 * i + 2]], axis=(0, 1)) for i in range(len(runners))])
    D = Yr[block].mean(0) - Yr[rest].mean(0)
    pat = np.outer(fit['V'][:, 0], fit['phi'][:, 0])
    cos_pat = float(np.sum(D * pat) / np.linalg.norm(D) / np.linalg.norm(pat))
    slow = {r: (meta[r]['Speed'], meta[r]['Type'], round(float(score[i]), 3)) for i, r in enumerate(runners)
            if float(meta[r]['Speed']) <= 2.4 and not block[i]}
    res['A'] = dict(block=[r for i, r in enumerate(runners) if block[i]], p=p, auc=auc,
                    skew_all=float(stats.skew(score)), skew_rest=float(stats.skew(score[rest])),
                    trial_r=float(np.corrcoef(tm[0::2], tm[1::2])[0, 1]), slow_outside=slow, cos_pattern=cos_pat)
    rep.append('A. SCORES (runner means of u_1, centred R = 4; module PL +, ST -)')
    rep.append(f'block P0015-P0032 (FX at 2.0/2.2 m/s, n = {block.sum()}): median {np.median(score[block]):+.3f}; '
               f'rest (n = {rest.sum()}): median {np.median(score[rest]):+.3f}; Mann-Whitney p = {p:.1e}, '
               f'AUC(rest > block) = {1 - auc:.2f}')
    rep.append(f'max block score {score[block].max():+.3f}, min rest score {score[rest].min():+.3f}')
    rep.append(f'skewness: all runners {res["A"]["skew_all"]:.2f}, without the block {res["A"]["skew_rest"]:.2f}; '
               f'trial 1 vs trial 2 means r = {res["A"]["trial_r"]:.2f}')
    rep.append(f'slow runners outside the block (speed, type, score): {slow}')
    rep.append(f'cosine of the component pattern v_1 phi_1^T with (block mean - rest mean) of the envelopes: {cos_pat:+.2f}')

    # B. Covariates among the rest.
    r_ = rest & np.isfinite(si)
    rk = lambda x: stats.rankdata(x)
    def partial(x, y, z):
        X = np.column_stack([np.ones(len(z)), rk(z)])
        ex = rk(x) - X @ np.linalg.lstsq(X, rk(x), rcond=None)[0]
        ey = rk(y) - X @ np.linalg.lstsq(X, rk(y), rcond=None)[0]
        return stats.pearsonr(ex, ey)
    cov = {k: stats.spearmanr(score[r_], v[r_]) for k, v in
           dict(strike_index=si, speed=speed, age=age, height=height, mass=mass).items()}
    ps = partial(score[r_], si[r_], speed[r_])
    psex, auc_sex = mw(score[r_ & male], score[r_ & ~male])
    X = np.column_stack([np.ones(r_.sum()), speed[r_], male[r_], age[r_], height[r_], mass[r_], si[r_]])
    beta, *_ = np.linalg.lstsq(X, score[r_], rcond=None)
    e = score[r_] - X @ beta
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (e @ e) / (len(e) - X.shape[1]))
    r2 = 1 - e @ e / np.sum((score[r_] - score[r_].mean()) ** 2)
    nonrear = si[r_] >= 0.333
    low = score[r_] <= np.percentile(score[r_], 20)
    tab = [[np.sum(low & nonrear), np.sum(low & ~nonrear)], [np.sum(~low & nonrear), np.sum(~low & ~nonrear)]]
    odds, pf = stats.fisher_exact(tab)
    res['B'] = dict(n=int(r_.sum()), spearman={k: [float(v.statistic), float(v.pvalue)] for k, v in cov.items()},
                    partial_si_speed=[float(ps.statistic), float(ps.pvalue)], sex=[psex, auc_sex], ols_r2=float(r2),
                    ols=dict(zip(['const', 'speed', 'male', 'age', 'height', 'mass', 'strike_index'],
                                 [[float(b), float(b / s)] for b, s in zip(beta, se)])),
                    fisher=dict(table=np.array(tab).tolist(), odds=float(odds), p=float(pf)))
    rep.append(f'\nB. COVARIATES AMONG THE OTHER {r_.sum()} RUNNERS (the block has no strike index)')
    rep.append('Spearman with the score: ' + '; '.join(f'{k} {v.statistic:+.2f} (p {v.pvalue:.2f})' for k, v in cov.items()))
    rep.append(f'strike index, partial on speed: {ps.statistic:+.2f} (p {ps.pvalue:.2f}); sex: Mann-Whitney p {psex:.2f}')
    rep.append(f'OLS R^2 {r2:.3f}; t: ' + ', '.join(f'{k} {v[1]:+.1f}' for k, v in res['B']['ols'].items() if k != 'const'))
    rep.append(f'lowest 20% of scores vs non-rearfoot strikers (SI >= 0.333, n = {nonrear.sum()}): table {tab}, '
               f'odds ratio {odds:.2f}, Fisher p {pf:.2f}')

    # C. Envelopes.
    share = np.sum(D ** 2, 1) / np.sum(D ** 2)
    rep.append('\nC. ENVELOPES (block mean - rest mean)')
    rep.append('share of the difference per muscle: ' + ', '.join(f'{m} {s:.2f}' for m, s in
                                                             sorted(zip(MUSCLES, share), key=lambda x: -x[1])))
    res['C'] = dict(share=dict(zip(MUSCLES, share.round(4).tolist())))
    for m in ('PL', 'ST'):
        j = MUSCLES.index(m)
        cf = np.array([coa_fwhm(Yr[i, j]) for i in range(len(runners))])
        coa = centred_phase(cf[:, 0])
        pc, _ = mw(coa[block], coa[rest])
        pw_, _ = mw(cf[block, 1], cf[rest, 1])
        sc = stats.spearmanr(score[rest], coa[rest])
        sw = stats.spearmanr(score[rest], cf[rest, 1])
        th = 2 * np.pi * cf[:, 0] / P
        cb = np.angle(np.mean(np.exp(1j * th[block]))) % (2 * np.pi) * P / (2 * np.pi)
        cr = np.angle(np.mean(np.exp(1j * th[rest]))) % (2 * np.pi) * P / (2 * np.pi)
        res['C'][m] = dict(coa_block=float(cb), coa_rest=float(cr), coa_p=pc, fwhm_block=float(np.median(cf[block, 1])),
                           fwhm_rest=float(np.median(cf[rest, 1])), fwhm_p=pw_,
                           rest_spearman_coa=[float(sc.statistic), float(sc.pvalue)],
                           rest_spearman_fwhm=[float(sw.statistic), float(sw.pvalue)])
        rep.append(f'{m}: CoA block {cb:.1f} vs rest {cr:.1f} (p {pc:.1e}); FWHM block {np.median(cf[block, 1]):.0f} vs rest '
                   f'{np.median(cf[rest, 1]):.0f} (p {pw_:.1e}); among the rest, score vs CoA {sc.statistic:+.2f} '
                   f'(p {sc.pvalue:.2f}), vs FWHM {sw.statistic:+.2f} (p {sw.pvalue:.2f})')

    # D. Gait timing.
    gt = []
    for r in runners:
        c, d = [], []
        for k in (1, 2):
            ct = np.loadtxt(os.path.join(a.data, 'Gait cycle parameters', 'ASCII', f'CYCLE_TIMES_{r}_0{k}.dat'),
                            skiprows=1, usecols=(1, 2))
            c += list(ct[:-1, 1])
            d += list(np.diff(ct[:, 0]))
        c, d = np.array(c), np.array(d)
        gt.append((c.mean(), d.mean(), np.mean(c / d)))
    gt = np.array(gt)
    rep.append('\nD. GAIT TIMING (runner means)')
    res['D'] = {}
    for j, k in enumerate(['contact_s', 'cycle_s', 'duty_factor']):
        pk, _ = mw(gt[block, j], gt[rest, j])
        sk = stats.spearmanr(score[rest], gt[rest, j])
        res['D'][k] = dict(block=float(np.median(gt[block, j])), rest=float(np.median(gt[rest, j])), p=pk,
                           rest_spearman=[float(sk.statistic), float(sk.pvalue)])
        rep.append(f'{k}: block {np.median(gt[block, j]):.3f} vs rest {np.median(gt[rest, j]):.3f} (p {pk:.1e}); among the '
                   f'rest, Spearman with the score {sk.statistic:+.2f} (p {sk.pvalue:.2f})')

    # E. Raw signals.
    ba = signal.butter(4, 50 / (FS / 2), 'high')
    raw, bad = {}, []
    for f in sorted(glob.glob(os.path.join(a.data, 'EMG', 'Raw', 'ASCII', 'RAW_EMG_*.dat'))):
        name = re.search(r'P\d{4}_0[12]', os.path.basename(f)).group(0)
        m = raw_metrics(f, ba)
        if m is None:
            bad.append(name)
        else:
            raw[name] = m
    per = {}
    for i, r in enumerate(runners):
        ms = [raw[f'{r}_0{k}'] for k in (1, 2) if f'{r}_0{k}' in raw]
        if ms:
            per[i] = dict(rms=np.mean([m['rms'] for m in ms], 0), mdf=np.mean([m['mdf'] for m in ms], 0),
                          corr={q: np.mean([m['corr'][q] for m in ms]) for q in ms[0]['corr']})
    ib = [i for i in per if block[i]]
    ir = [i for i in per if rest[i]]
    rms = np.array([per[i]['rms'] for i in per])
    idx = list(per)
    rmsb, rmsr = np.array([per[i]['rms'] for i in ib]), np.array([per[i]['rms'] for i in ir])
    mdfb, mdfr = np.array([per[i]['mdf'] for i in ib]), np.array([per[i]['mdf'] for i in ir])
    rep.append(f'\nE. RAW SIGNALS (50 Hz high-pass; {len(raw)} trials, {len(bad)} with non-finite values skipped {bad if bad else ""})')
    res['E'] = dict(skipped=bad, rms={}, mdf={}, corr={})
    lines_rms, lines_mdf = [], []
    for j, mu in enumerate(MUSCLES):
        p1, _ = mw(rmsb[:, j], rmsr[:, j])
        p2, _ = mw(mdfb[:, j], mdfr[:, j])
        res['E']['rms'][mu] = dict(block=float(np.median(rmsb[:, j])), rest=float(np.median(rmsr[:, j])), p=p1)
        res['E']['mdf'][mu] = dict(block=float(np.median(mdfb[:, j])), rest=float(np.median(mdfr[:, j])), p=p2)
        lines_rms.append(f'{mu} {np.median(rmsb[:, j]) / np.median(rmsr[:, j]):.2f}{"*" if p1 < 0.001 else ""}')
        lines_mdf.append(f'{mu} {np.median(mdfb[:, j]):.0f}/{np.median(mdfr[:, j]):.0f}{"*" if p2 < 0.001 else ""}')
    rep.append('RMS, block median / rest median (* p < 0.001): ' + ', '.join(lines_rms))
    rep.append('median frequency Hz, block / rest (* p < 0.001): ' + ', '.join(lines_mdf))
    for q in per[idx[0]]['corr']:
        cb_ = np.array([per[i]['corr'][q] for i in ib])
        cr_ = np.array([per[i]['corr'][q] for i in ir])
        pq, _ = mw(cb_, cr_)
        res['E']['corr'][q] = dict(block=float(np.median(cb_)), rest=float(np.median(cr_)), p=pq)
        rep.append(f'zero-lag correlation {q}: block median {np.median(cb_):+.3f}, rest {np.median(cr_):+.3f} (p {pq:.1e})')

    # F. Channel identity.
    Bm, Rm = Yr[block].mean(0), Yr[rest].mean(0)
    Cc = (Bm / np.linalg.norm(Bm, axis=1, keepdims=True)) @ (Rm / np.linalg.norm(Rm, axis=1, keepdims=True)).T
    jp = MUSCLES.index('PL')
    swing = [int(np.sum(Yr[g, jp].argmax(1) >= P // 2)) for g in (block, rest)]
    res['F'] = dict(cos=Cc.round(3).tolist(), pl_peak_in_swing=dict(block=[swing[0], int(block.sum())],
                                                                      rest=[swing[1], int(rest.sum())]))
    rep.append('\nF. CHANNEL IDENTITY (cosine of block mean envelopes with rest mean envelopes)')
    for j, mu in enumerate(MUSCLES):
        k = int(np.argmax(Cc[j]))
        rep.append(f'  block {mu:3s}: same channel {Cc[j, j]:.2f}; best match rest {MUSCLES[k]} {Cc[j, k]:.2f}')
    rep.append(f'PL envelope peaks in swing: block {swing[0]} of {block.sum()}, rest {swing[1]} of {rest.sum()}')

    with open(os.path.join(a.out, 'report.txt'), 'w') as fh:
        fh.write('\n'.join(rep) + '\n')
    with open(os.path.join(a.out, 'component.json'), 'w') as fh:
        json.dump(res, fh, indent=1)

    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    pn = np.array([int(r[1:]) for r in runners])
    ax[0, 0].scatter(pn[rest], score[rest], s=12, label='rest')
    ax[0, 0].scatter(pn[block], score[block], s=12, color='C3', label='P0015-P0032 (FX 2.0/2.2 m/s)')
    ax[0, 0].axhline(0, color='k', lw=0.5)
    ax[0, 0].set(xlabel='participant', ylabel='mean u_1', title='component score by runner')
    ax[0, 0].legend(fontsize=8)
    tp = np.arange(P)
    for j, (mu, ls) in enumerate([('PL', '-'), ('ST', '--')]):
        k = MUSCLES.index(mu)
        ax[0, 1].plot(tp, Yr[rest, k].mean(0), 'C0' + ls, label=f'{mu} rest')
        ax[0, 1].plot(tp, Yr[block, k].mean(0), 'C3' + ls, label=f'{mu} block')
    ax[0, 1].axvline(100, color='k', lw=0.8)
    ax[0, 1].set(xlabel='points (stance | swing)', title='mean envelopes')
    ax[0, 1].legend(fontsize=8)
    ax[0, 2].bar(MUSCLES, share)
    ax[0, 2].set(title='share of the block - rest difference per muscle')
    ax[1, 0].bar(MUSCLES, np.median(rmsb, 0) / np.median(rmsr, 0))
    ax[1, 0].axhline(1, color='k', lw=0.6)
    ax[1, 0].set(title='raw RMS (50 Hz high-pass), block / rest medians')
    w = 0.4
    xm = np.arange(13)
    ax[1, 1].bar(xm - w / 2, np.median(mdfr, 0), w, label='rest')
    ax[1, 1].bar(xm + w / 2, np.median(mdfb, 0), w, color='C3', label='block')
    ax[1, 1].set_xticks(xm, MUSCLES)
    ax[1, 1].set(ylabel='Hz', title='raw median frequency')
    ax[1, 1].legend(fontsize=8)
    qs = list(per[idx[0]]['corr'])
    data_ = []
    for q in qs:
        data_ += [[per[i]['corr'][q] for i in ir], [per[i]['corr'][q] for i in ib]]
    bp = ax[1, 2].boxplot(data_, positions=np.arange(len(data_)) + np.repeat(np.arange(len(qs)), 2), widths=0.7,
                          patch_artist=True)
    for n_, b_ in enumerate(bp['boxes']):
        b_.set_facecolor('C3' if n_ % 2 else 'C0')
    ax[1, 2].set_xticks(np.arange(len(qs)) * 3 + 0.5, qs)
    ax[1, 2].axhline(0, color='k', lw=0.5)
    ax[1, 2].set(title='zero-lag correlation of raw channels (rest | block)')
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'component.png'), dpi=100)
    print('\n'.join(rep))


if __name__ == '__main__':
    main()
