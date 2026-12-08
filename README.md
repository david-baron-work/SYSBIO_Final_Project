# SYSBIO Final Project: OLIFT on running EMG (Santuz et al. 2018)

Code for the SB200 report figure and numbers on whether orthogonal OLIFT recovers the running muscle synergies of
Santuz et al. (2018), Front. Physiol. 9:1509. Data: Zenodo 10.5281/zenodo.1254380 (13 right-leg muscles, 117
runners after exclusions, 2 trials x 30 gait cycles each, 200 points per cycle).

These scripts read saved results; they do not fit OLIFT themselves. Every input comes from the
`Running_EMG_OLIFT_results` folder (not included here), mainly the rank-5 orthogonal OLIFT fit
`10_jolt_cleaned_orthogonal/olift_fits/factors/centred_R5.npz` and the per-trial NMF targets
`9_jolt_cleaned/nmf/targets.npz`.

| Script | Output |
| --- | --- |
| `code/make_fig_groups.py` | Fig. 3: the five OLIFT groups at R = 5, muscle weights with 95% bootstrap intervals and activation curves on the mean stride, against the NMF targets (PDF + PNG) |
| `code/variance_split_span_tempted.py` | Runner / trial / cycle variance shares of each OLIFT score; how much of the mean stride lies in the span of the maps; match of FTSVD (TEMPTED) loadings to the OLIFT modules (printed) |
| `code/substudy_split_and_target_match.py` | The same variance split within sub-studies; best match of each method's modules (OLIFT, PCA, varimax PCA, pooled NMF, ICA, CP, MFPCA) to the four NMF targets (printed) |
| `code/target_match_all_methods.py` | Target match for every method's full-sample fit, including FTSVD at R = 4 and 5 (printed) |

## Run

Requires Python 3 with numpy and matplotlib.

```bash
python code/make_fig_groups.py --results path/to/Running_EMG_OLIFT_results --out fig_groups.pdf
python code/variance_split_span_tempted.py path/to/Running_EMG_OLIFT_results
python code/substudy_split_and_target_match.py path/to/Running_EMG_OLIFT_results
python code/target_match_all_methods.py path/to/Running_EMG_OLIFT_results
```
