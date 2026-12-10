# CIS-to-MS prediction: leakage audit and cross-cohort validation

Code for the paper:

> Mercan B, Apaydın Üstün M. *Auditing Machine Learning Prediction of Conversion from Clinically Isolated Syndrome to Multiple Sclerosis: Data Leakage, Evaluation Design and Cross-Cohort Transportability.* (under review)

The code reproduces every table and figure in the paper from the two public datasets. It covers:

- a leakage-controlled benchmark: four model families evaluated with 10 times repeated nested 5-fold cross-validation;
- a leakage audit (conditions A1–A7), where practices found in published studies are added one at a time, with control conditions for SMOTE (A2c, A2r) and for model selection (A6g);
- a screen for outcome-dependent missingness that runs before any model is fitted;
- training on one cohort and testing on the other (C1, C2);
- SHAP stability and agreement with a meta-analysis;
- sensitivity analyses without spinal cord lesions (S1) and without the harmonised cortical/juxtacortical lesion variable (S2).

## Data

Both datasets are public under a CC BY 4.0 licence and are included in `data/raw/` with attribution:

| File | Source | SHA-256 |
| --- | --- | --- |
| `mx_data_base.xlsx` | Pineda B, Flores Rivera JJ. Mendeley Data, V1, 2023. doi:10.17632/8wk5hjx7x2.1 | `070bfe92c78ef3b0bbd3169b61b8befa98c687b61322298b9143d540ae3c00d7` |
| `lt_database.xlsx` | Čelpačenko I. Mendeley Data, V1, 2022. doi:10.17632/yjfydt34rs.1 | `0e9e56026c9de83c38edbe934cd93a4e44cd845507a0e844a4b3d1926e1e8880` |

Check the files with `sha256sum -c data/raw/SHA256SUMS`. The files are unchanged copies of the originals. All recoding happens in `src/data.py`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.13; package versions are pinned in `requirements.txt`.

On Windows, PowerShell may refuse to run `activate`. In that case call the environment's Python directly: `.venv\Scripts\python.exe run_all.py ...`.

## Run

```bash
python run_all.py --list                                # list all conditions
python run_all.py --smoke --models lr xgb --n-jobs 4    # quick test on synthetic data
python run_all.py --all --n-jobs 8                      # all experiments on the real data
python run_all.py --only B1 B2 C1 C2 --n-jobs 8         # a subset
python run_all.py --revision --n-jobs 8                 # only the control conditions A2c, A2r, A6g
python run_all.py --only S2_B1 S2_B2 S2_C1 S2_C2 --n-jobs 10   # only sensitivity analysis S2
python src/missingness_screen.py                        # missingness screen (seconds)
python src/table1.py                                    # cohort characteristics
python src/summarize.py results/raw                     # tables and figures
python src/summarize_controls.py results/raw            # tables for A2c, A2r, A6g
python reanalysis/single_splits_fixed.py                # A6f (about 2 minutes)
python reanalysis/daniel_rerun.py                       # rerun of a published notebook (about 35 minutes; needs impyute==0.0.8)
python reanalysis/supplementary_figures.py              # Supplementary Figures S1 and S2 (after daniel_rerun.py)
```

- `--n-jobs` is the number of CPU cores to use.
- Every finished unit of work (one outer fold, one seed, one split) is saved under `results/raw/`. If a run stops, the same command resumes where it left off.
- The full run took about five hours on a 12-core laptop; the control conditions took about another hour and a half, and sensitivity analysis S2 about half an hour.

## Outputs

`results/tables/` holds the tables and figures as reported in the paper:

| File | Paper |
| --- | --- |
| `table3_within_cohort.csv` | Table 3 |
| `table2_leakage.csv` | Table 4 |
| `table2b_single_splits.csv`, `table2c_single_splits_a6g.csv` | Table 5 |
| `table4_cross_cohort.csv` | Table 6 |
| `table5_shap_vs_meta.csv` | Section 3.6 |
| `table_missingness_screen.csv`, `table_missingness_joint.csv` | Section 3.2 |
| `supp_s1_rule.csv`, `supp_s1_within.csv`, `supp_s1_cross.csv` | Supplementary Table S4 |
| `supp_s2_rule.csv`, `supp_s2_within.csv`, `supp_s2_cross.csv` | Supplementary Table S9 |
| `supp_calibration_bootstrap.csv` | Supplementary Table S5 |
| `supp_smote_decomposition.csv` | Supplementary Table S6 |
| `supp_smote_metrics.csv` | Supplementary Table S7 |
| `a6g_choices.csv` | Section 3.4 (model chosen by A6g on each split) |
| `supp_model_comparisons.csv`, `supp_common_vs_full.csv`, `supp_shap_stability.csv`, `supp_shap_under_A1.csv` | Sections 3.3, 3.4, 3.6 |
| `figure1_literature_vs_ours.png`, `figure2_roc_calibration.png`, `figure3_shap_summary.png` | Figures 1–3 |
| `supp_daniel_rerun.csv` | Supplementary Table S10 |
| `supp_a6f_single_splits.csv`, `supp_a6f_per_split.csv` | Supplementary Table S11, Section 3.4 |
| `supp_figure_s1_timeline.png`, `supp_figure_s2_edss_imputed.png` | Supplementary Figures S1 and S2 |
| `supp_a1b_imputed_edss.csv`, `supp_daniel_rerun_imputed.csv` | Section 4.1, Supplementary Figure S2 |

The file names come from an earlier numbering and differ from the table numbers in the paper; the second column gives the mapping.

`results/literature_values.csv` lists the published results shown in Figure 1 and Supplementary Table S3. `results/meta_evidence.csv` holds the pooled odds ratios taken from Zafra-Sierra et al. (2026) before any model was fitted.

## Fold-level predictions

All out-of-fold and cross-cohort predictions of the paper are archived separately on Zenodo (version 1.2, doi:[10.5281/zenodo.24951033](https://doi.org/10.5281/zenodo.24951033)) as two files:

- `fold_level_predictions.csv.gz`: one row per patient per test fold or seed. Columns: `condition`, `model`, `repeat`, `fold` (nested CV) or `seed` (cross-cohort), `patient_row` (row of the cohort as returned by `src/data.py`), `y`, `score` (used for AUC; decision function for SVM), `proba` (used for calibration), `threshold`.
- `single_split_aucs.csv`: test AUC of each of the 100 random splits in A5, A6 and A6g; for A6g also the inner cross-validation AUC of the chosen candidate.

Version 1.1 of the archive adds the control conditions A2c, A2r and A6g, and version 1.2 adds sensitivity analysis S2; the rows of earlier versions are unchanged.

These files let anyone check the reported numbers without rerunning the models.

## Layout

```
data/raw/               the two datasets and their checksums
src/data.py             loading, recoding, feature sets
src/pipeline.py         models, search spaces, imputation pipeline
src/metrics.py          metrics, calibration, bootstrap, corrected t-tests
src/runner.py           nested CV, cross-cohort and single-split engines with checkpoints
src/experiments.py      condition definitions A1–A7 (with controls A2c, A2r, A6g), B1–B4, C1–C2, S1, S2
src/missingness_screen.py  screen for outcome-dependent missingness
src/summarize.py        tables and figures
src/summarize_controls.py  tables for the control conditions
src/table1.py           cohort characteristics
src/smoke.py            synthetic data for testing the code
run_all.py              entry point
reanalysis/             analyses added after version 1.2.0: A6f, the rerun of a published notebook, Supplementary Figures S1-S2
```

## Changes

- 1.3.0 (December 2026): `reanalysis/` with condition A6f (single splits with fixed settings), a rerun of the published Mexican random forest notebook of Daniel et al. (2024) with EDSS ablations and a recorded/missing indicator, and Supplementary Figures S1 and S2, all added post hoc. Results of earlier versions are unchanged.
- 1.2.0 (December 2026): sensitivity analysis S2 (B1, B2, C1 and C2 without the cortical/juxtacortical lesion variable), added post hoc; S2 tables in `src/summarize.py`. Results of earlier versions are unchanged.
- 1.1.0 (December 2026): control conditions A2c, A2r and A6g, added post hoc; `src/summarize_controls.py`; A6g band in Figure 1. Results of version 1.0.0 are unchanged.
- 1.0.0 (December 2026): first release.

## Citation

If you use this code, please cite the paper and the archived version of this repository (`CITATION.cff`). Please also cite the two datasets.

- Code, all versions: doi:[10.5281/zenodo.24841339](https://doi.org/10.5281/zenodo.24841339) (resolves to the latest version); version 1.3.0: doi:[10.5281/zenodo.25070167](https://doi.org/10.5281/zenodo.25070167); version 1.2.0: doi:[10.5281/zenodo.24951118](https://doi.org/10.5281/zenodo.24951118); version 1.1.0: doi:[10.5281/zenodo.24876327](https://doi.org/10.5281/zenodo.24876327); version 1.0.0: doi:[10.5281/zenodo.24841340](https://doi.org/10.5281/zenodo.24841340)
- Fold-level predictions: version 1.2 doi:[10.5281/zenodo.24951033](https://doi.org/10.5281/zenodo.24951033); version 1.1 doi:[10.5281/zenodo.24876346](https://doi.org/10.5281/zenodo.24876346); version 1.0 doi:[10.5281/zenodo.24841360](https://doi.org/10.5281/zenodo.24841360)

## Licence

Code: MIT (see `LICENSE`). Datasets: CC BY 4.0, by their original authors.
