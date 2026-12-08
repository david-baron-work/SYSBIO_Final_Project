# SYSBIO Final Project: OLIFT on running EMG (Santuz et al. 2018)

Code for the SB200 report on whether orthogonal OLIFT recovers the running muscle synergies of Santuz et al.
(2018), Front. Physiol. 9:1509. Data: Zenodo 10.5281/zenodo.1254380 (13 right-leg muscles, 117 runners after
exclusions, 2 trials x 30 gait cycles each, 200 points per cycle).

## Fitting OLIFT

| Script | Role |
| --- | --- |
| `code/olift.py` | The OLIFT algorithm: basis functions, deflation search, ALS refinement with orthonormal maps |
| `code/santuz_olift.py` | Fits OLIFT to the gait cycles and scores each component against the paper's synergies |
| `code/santuz_precheck.py` | Loads the dataset and builds the synergy targets; imported by `santuz_olift.py` |

The report's rank-5 fit (orthonormal maps, mean stride removed, sub-study P0015-P0032 left out, periodic Fourier
basis with M = 15):

```bash
python code/santuz_olift.py --data path/to/santuz2018 --R 5 --versions centred --orthogonal \
    --exclude P0015 P0016 P0017 P0018 P0019 P0020 P0021 P0022 P0023 P0024 P0025 P0026 P0027 P0028 P0029 P0030 P0031 P0032 \
    --envelopes path/to/cleaned.npz:Y_after --out results/olift_R5
```

It takes about 2 minutes and writes `centred_R5.npz` (factors U, V, C, phi), `mean.npz` (the mean stride Ybar),
a report and a figure. `--data` is the extracted Zenodo archive. `--envelopes` is the jolt-cleaned envelopes
made by `santuz_jolt.py` (not included here); without it the fit runs on the paper's filtered envelopes.

## Figure and numbers

These scripts read saved results from the `Running_EMG_OLIFT_results` folder (not included here), mainly the fit
above (`10_jolt_cleaned_orthogonal/olift_fits/factors/centred_R5.npz`) and the per-trial NMF targets
(`9_jolt_cleaned/nmf/targets.npz`).

| Script | Output |
| --- | --- |
| `code/make_fig_groups.py` | Fig. 3: the five OLIFT groups at R = 5, muscle weights with 95% bootstrap intervals and activation curves on the mean stride, against the NMF targets (PDF + PNG) |
| `code/variance_split_span_tempted.py` | Runner / trial / cycle variance shares of each OLIFT score; how much of the mean stride lies in the span of the maps; match of FTSVD (TEMPTED) loadings to the OLIFT modules (printed) |
| `code/substudy_split_and_target_match.py` | The same variance split within sub-studies; best match of each method's modules (OLIFT, PCA, varimax PCA, pooled NMF, ICA, CP, MFPCA) to the four NMF targets (printed) |
| `code/target_match_all_methods.py` | Target match for every method's full-sample fit, including FTSVD at R = 4 and 5 (printed) |

```bash
python code/make_fig_groups.py --results path/to/Running_EMG_OLIFT_results --out fig_groups.pdf
python code/variance_split_span_tempted.py path/to/Running_EMG_OLIFT_results
python code/substudy_split_and_target_match.py path/to/Running_EMG_OLIFT_results
python code/target_match_all_methods.py path/to/Running_EMG_OLIFT_results
```

Requires Python 3 with numpy, scipy and matplotlib.
