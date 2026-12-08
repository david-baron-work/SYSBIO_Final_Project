"""Central figure of the SB200 report (Fig. 3): the five orthogonal-OLIFT groups at R = 5.

Top row: muscle weights v_s (unit length) with 95% runner-bootstrap intervals (1,000 draws,
all 117 runners), and the matching per-trial NMF target weights (open circles) where a target exists.
Bottom row: the activation curve P_s(t) = v_s^T Ybar(t) on the mean stride, with the matching
per-trial NMF target primitive (dashed grey, rescaled to the same peak).

Usage:
    python make_fig_groups.py --results path/to/Running_EMG_OLIFT_results --out fig_groups.pdf
Inputs (all inside --results):
    10_jolt_cleaned_orthogonal/olift_fits/factors/centred_R5.npz   (V, 13 x 5)
    10_jolt_cleaned_orthogonal/olift_fits/factors/mean.npz         (Ybar, 13 x 200; muscle names)
    9_jolt_cleaned/nmf/targets.npz                                 (per-trial NMF targets)
    27_rank_plots/bootstrap_ci_modules.csv                         (bootstrap intervals)
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GROUPS = [  # (OLIFT column in V, bootstrap name, target class or None, title, verdict)
    (0, "weight acceptance", "weight acceptance", "Weight acceptance", "recovered"),
    (1, "propulsion", "propulsion", "Propulsion", "recovered"),
    (2, "hamstrings", "late swing", "Hamstrings", "late swing: partly"),
    (3, "tibialis anterior", "early swing", "Tibialis anterior", "early swing: partly"),
    (4, "soleus", None, "Soleus", "no counterpart"),
]
COLORS = ["#2F6FD0", "#E4572E", "#E0A100", "#1A9E77", "#7A5CC6"]  # TA in the early-swing hue of Fig. 1
INK, MUTED, GRID = "#191919", "#666666", "#D9D9D9"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="Running_EMG_OLIFT_results")
    ap.add_argument("--out", default="fig_groups.pdf")
    a = ap.parse_args()
    r = a.results
    fit = np.load(os.path.join(r, "10_jolt_cleaned_orthogonal/olift_fits/factors/centred_R5.npz"))
    mean = np.load(os.path.join(r, "10_jolt_cleaned_orthogonal/olift_fits/factors/mean.npz"))
    tg = np.load(os.path.join(r, "9_jolt_cleaned/nmf/targets.npz"))
    V, Ybar = fit["V"], mean["Ybar"]
    muscles = [str(m) for m in mean["muscles"]]
    classes = [str(c) for c in tg["classes"]]
    ci = {}
    with open(os.path.join(r, "27_rank_plots/bootstrap_ci_modules.csv")) as fh:
        for row in csv.DictReader(fh):
            if row["sample"] == "all":
                ci[(row["name"], row["muscle"])] = (float(row["lo"]), float(row["hi"]))

    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                         "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 5, figsize=(7.0, 2.3), gridspec_kw={"height_ratios": [1.15, 1]})
    x = np.arange(13)
    t = np.arange(1, 201)
    for k, (s, bname, tclass, title, verdict) in enumerate(GROUPS):
        v = V[:, s]
        col = COLORS[k]
        ax = axes[0, k]
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.bar(x, v, width=0.7, color=col, edgecolor="white", linewidth=0.4, zorder=2)
        lo = np.array([ci[(bname, m)][0] for m in muscles])
        hi = np.array([ci[(bname, m)][1] for m in muscles])
        ax.vlines(x, lo, hi, color=INK, lw=0.7, zorder=3)
        if tclass is not None:
            w = tg["modules"][classes.index(tclass)]
            w = w / np.linalg.norm(w)
            ax.plot(x, w, "o", ms=3.2, mfc="white", mec=INK, mew=0.7, zorder=4)
            cosv = abs(float(v @ w))
            verdict_line = f"{verdict}, {cosv:.2f}"
        else:
            verdict_line = verdict
        ax.set_title(f"{title}\n{verdict_line}", fontsize=6.5, color=INK, pad=3)
        ax.set_xticks(x)
        ax.set_xticklabels(muscles, rotation=90, fontsize=5.5)
        ax.set_ylim(-0.45, 1.05)
        ax.set_yticks([-0.4, 0, 0.5, 1.0] if k == 0 else [])
        ax.grid(axis="y", color=GRID, lw=0.4, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if k == 0:
            ax.set_ylabel("weight $v_s(j)$")

        ax = axes[1, k]
        p = v @ Ybar
        ax.axvline(100.5, color=MUTED, lw=0.6, ls=(0, (3, 2)))
        if tclass is not None:
            h = tg["primitives"][classes.index(tclass)]
            ax.plot(t, h / h.max() * p.max(), color=MUTED, lw=1.0, ls=(0, (3, 1.5)))
        ax.plot(t, p, color=col, lw=1.6)
        ax.plot(t[p.argmax()], p.max(), "o", ms=3.5, color=col, mec="white", mew=0.6, clip_on=False)
        ax.set_xlim(1, 200)
        ax.set_xticks([1, 100, 200])
        ax.set_xticklabels(["TD", "LO", "TD"])
        ax.set_ylim(min(-0.05, p.min() - 0.02), 1.1)
        ax.set_yticks([0, 0.5, 1.0] if k == 0 else [])
        ax.grid(axis="y", color=GRID, lw=0.4)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if k == 0:
            ax.set_ylabel("$P_s(t)=v_s^{\\top}\\bar Y(t)$")
        ax.text(0.97, 0.93, f"peak {p.argmax() + 1}", transform=ax.transAxes, ha="right",
                va="top", fontsize=6, color=MUTED)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.5)
    fig.savefig(a.out, dpi=300)
    if a.out.endswith(".pdf"):
        fig.savefig(a.out[:-4] + ".png", dpi=300)


if __name__ == "__main__":
    main()
