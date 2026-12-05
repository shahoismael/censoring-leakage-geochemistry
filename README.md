# censoring-leakage-geochemistry

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22713065.svg)](https://doi.org/10.5281/zenodo.22713065) [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-censoring--leakage--geochemistry-yellow)](https://huggingface.co/datasets/shahoismael/censoring-leakage-geochemistry)

Code, results and figures for:

> **Spatial Cross-Validation Misses Detection-Limit Censoring Leakage in Multi-Survey Geochemical Machine Learning**

Every survey reports concentrations against detection limits chosen by its own
laboratory, so the pattern of non-detects belongs to the analytical protocol as much
as to the rock. When surveys are pooled to train a model, that pattern becomes a
legible marker of which survey a sample came from. This repository contains the
pipeline that measures what the marker costs.

Headline results, all reproducible from `code/`:

| | |
|---|---|
| Censoring pattern classifies survey (no concentrations used) | 0.978 balanced accuracy, chance 0.333 |
| Random minus leave-one-survey-out R², primary arm | +0.589 [+0.415, +0.771] |
| Share of that gap recovered by spatial blocking | 4.5 % on the primary arm (2.0 % – 7.9 % across substantive arms) |
| Simulation E0c: share of the gap added by censoring that spatial blocking recovers | 0.9 % (+0.008 [−0.009, +0.024] of +0.878 [+0.670, +1.110]) |
| Simulation E0d: same share with blocks 10, 25, 50 and 75 wide (survey width 100) | at most 5.0 % (+0.044 [+0.018, +0.068] at width 50) |
| Inflation vs cross-survey detection-limit ratio | Spearman ρ = +0.379 [+0.135, +0.594] |
| Cost of harmonising to a common floor | 16,138 resolved values discarded in GEMAS |

---

## Data is not in this repository

The surveys are third-party releases and are not redistributed here. Download them
from the providers and check each file against its SHA-256:

| Survey | File | Source | SHA-256 |
|---|---|---|---|
| NASGL (USA, A horizon) | `NASGL/Appendix_3b_Ahorizon_18Sept2013.txt` | https://doi.org/10.3133/ds801 | `462821c1164b5b4c27905a3ea62a22fa3f6172da09125d8f80ec5b2f6a69a202` |
| NGSA (Australia) | `NGSA/Rec2011_020_110706.csv` | https://doi.org/10.11636/Record.2011.020 | `d9fa6d5b92642c56cc0b1ea7cc1ca22b763cde283cb71dc7194004a005f87812` |
| GEMAS (Europe, Ap aqua regia) | `GEMAS/GEMAS_Ap_AquaRegia_XRF.csv` | EuroGeoSurveys Geochemistry Expert Group | `3d1cfc4e4ef8ea2de5da9efc8937933ee28d245418a768230441c8407b7782d4` |
| PWGD v2.3 (censored file) | `PWGD_v23/USGSPWDBv2.3c.csv` | https://doi.org/10.5066/F7J964W8 | `8fbb3f5aaf8a08ec9a9963f469a63bfdb287b9eab2ad88ae2e7191b4976f2217` |
| PWGD v2.3 (non-detects deleted) | `PWGD_v23/USGSPWDBv2.3n.csv` | https://doi.org/10.5066/F7J964W8 | `c9f3c23d1965e4be0ec9cac58b9e4e3f1a091b5177eb4cbaeeec674020e1f9f0` |
| PWGD v3.0 | `PWGD/USGS_NPWGDv3_excel.xlsx` | https://doi.org/10.5066/P9DSRCZJ | `f201cdfdab7e3a29b4e3422a74af8e116db347730a4e0e00e0e11c53d17f7c79` |

Check a file in PowerShell with `Get-FileHash <file> -Algorithm SHA256`.

Folder layout: the scripts in `code/` read from `../02-datasets/` and write to
`../05-results/`. Create those two folders next to `code/` and place the files above
under `02-datasets/`. The published outputs are in `results/` of this repository.
`00_ingest.py` reports exactly what it found and fails loudly rather than guessing.

---

## Running the pipeline

Scripts run in numbered order. Each writes to `05-results/` and prints a report
that states its own verdict, including when that verdict is a failure.

```
00_ingest.py              raw survey files -> aligned concentration, mask and limit tables
01_audit.py               detection-limit audit, discordant-pair test          [E0a, E1c]
02_simulate.py            dose-response simulation, 2,000 repetitions          [E0b]
02b_simulate_spatial_blocking.py  spatially structured simulation, blocked CV   [E0c]
02c_simulate_block_size_sweep.py  block-size sweep, 10 to 75 (survey width 100)   [E0d]
03_masks.py               mask as an identity channel, survival indicator      [E1a, E1b, E1d]
03_figure_dose_response.py    Figure 1
04_transform.py           pooled composition, frozen log-ratio geometry
05_regimes.py             four censoring-handling regimes, variable screen     [E2]
06_models.py              task definition, model zoo, measured grid cost
07_pipeline_selftest.py   pre-flight: run this before the grid
07_validate.py            three validation protocols, checkpointed             [E3]
08_stats.py               bootstrap intervals, paired tests, falsification test
09_report.py              tables and figure data
10_figures.py             Figures 2 and 3
```

Two notes on cost. `07_validate.py` takes roughly 5.6 hours for 44 targets and
checkpoints every fold, so an interrupted run resumes with the same command.
`07_pipeline_selftest.py` takes minutes and should pass before you start it.

Requires Python 3.10+, `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`,
`matplotlib`, and `pyarrow` if you want Parquet rather than gzipped CSV. The exact
versions used for the published results are pinned in `requirements.txt`:

```
pip install -r requirements.txt
```

---

## What each output file contains

`DATA_DICTIONARY.md` describes every file in `results/` and `figures/`, every
column, and its unit. Concentrations and detection limits are in mg/kg throughout.

---

## What is checked, and how

The pre-flight suite (`07_pipeline_selftest.py`) tests the validation machinery
rather than the science, because a long run that finishes is not a run that is
correct:

- the target never reaches the model as a feature, verified by correlation
- two identical fits agree to the bit
- a permuted target returns R² that is not materially positive
- no spatial block appears on both sides of a fold
- leave-one-survey-out leaves no part of the held-out survey in training
- every regime is scored on identical rows
- the checkpoint contains no conflicting duplicates

---

## Reading the results honestly

Several outputs run against the paper's own framing and are kept as they are:

- the censoring mask predicts **survey** at 0.978, but mask density predicts
  **concentration** at only +0.016, and adding the full mask as features changes
  leave-one-survey-out R² by −0.012 [−0.059, +0.003]; this points to the substituted
  values, rather than the mask supplied as a feature, as the main route;
- the pre-specified primary representation (isometric log-ratio) is outperformed
  under leave-one-survey-out by raw concentrations;
- the within-survey discordant-pair test (E1c) fails, and is reported as a negative
  result with its mechanism rather than removed;
- complete-case deletion over all 44 shared elements keeps 3 NASGL and 2 NGSA samples,
  so it is reported as infeasible, not compared.

Four design corrections were made after seeing results — a GEMAS mask rule that
discarded the most heavily censored elements, an E1d feature selection that was
circular, an acceptance gate that was unsatisfiable by construction, and the
falsification verdict, first required of every isometric log-ratio arm and then
restricted to the primary arm (under the first rule the test fails, because the
mask-feature control includes zero). They are in the scripts' docstrings, in the
printed reports and in the paper.

---

## Citation

Software and derived results: Hassen SI, Sulaiman DA, Abdulkhader SI. *Spatial Cross-Validation Misses Detection-Limit Censoring Leakage in Multi-Survey Geochemical Machine Learning: Code and Derived Results.* Zenodo. https://doi.org/10.5281/zenodo.22713065 (this DOI always
resolves to the latest version). Machine-readable metadata are in `CITATION.cff`.
Cite a tagged release, not `main`.

Paper: Hassen SI, Sulaiman DA, Abdulkhader SI. *Spatial Cross-Validation Misses Detection-Limit
Censoring Leakage in Multi-Survey Geochemical Machine Learning.* Submitted to Royal Society Open Science.

## Licence

MIT for everything under `code/`. CC BY 4.0 for `results/` and `figures/`.
