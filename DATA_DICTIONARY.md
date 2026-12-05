# Data dictionary

Every file in `results/` and `figures/`, with its columns and units.

## Conventions used in every file

| Item | Meaning | Unit |
|---|---|---|
| `survey` | NASGL (USA), NGSA (Australia) or GEMAS (Europe) | – |
| `element`, `target` | Chemical symbol. `target` is the element being predicted | – |
| concentrations, `lod*`, `detection_limit`, `common_floor`, `median_measured`, `min_measured` | All converted to one unit on ingest (wt. % inputs × 10,000) | mg/kg |
| `*_pct`, `pct_*`, `*_pct_*` | Percentage | % |
| `r2*`, `inflation*`, `blocking_recovers*`, `recovers*`, `mask_gain*`, `spatial_optimism*` | Coefficient of determination (R²) or a difference of two R² values | dimensionless |
| `balanced_accuracy*`, `macro_f1*`, `kappa*`, `auc_*`, `no_information_rate` | Classification scores, 0 to 1 | dimensionless |
| `lod_ratio*`, `dominance_ratio`, `retention_disparity*`, `signal_to_noise` | Ratio of two like quantities | dimensionless |
| `*_lo`, `*_hi`, `ci_low`, `ci_high` | Bounds of the bootstrap 95 % interval on the **median** (2,000 draws, seeded) | as the quantity |
| `*_mean` | Mean across repetitions, reported beside the median | as the quantity |
| `*_sd` | Standard deviation across cross-validation folds or draws | as the quantity |
| `n_*` | Count | count |
| `disparity` | Simulation dial: extra censoring rate given to the most censored survey (0 to 0.95) | fraction |
| `censor_rate` | Fraction of all cells censored in a simulated pool | fraction |
| `regime` | Censoring handling: `substitution` (limit/2), `mask_feature` (substitution plus the non-detect mask as features), `common_floor` (every survey censored at the highest limit) | – |
| `representation` | `raw` (log concentration), `clr` (centred log-ratio), `ilr` (isometric log-ratio), `none` (baselines that use no concentrations) | – |
| `model` | `ridge`, `xgb_regression`, `xgb_aft` (accelerated failure time), baselines `survey_mean`, `coordinates_only`, `mask_density_only` | – |
| `protocol` | `random` (pooled random 5-fold), `blocked` (spatial blocks), `loso` (leave-one-survey-out) | – |
| `inflation` | R² under `random` minus R² under `loso` | dimensionless |
| `blocking_recovers` | R² under `random` minus R² under `blocked` | dimensionless |
| Booleans | `True` / `False` | – |
| Empty cell | Not applicable or not available (e.g. a survey that does not report that element) | – |

Significance: `p_value` is two-sided; `p_value_bh` is Benjamini–Hochberg adjusted.

---

## 00 – ingest (`00_ingest.py`)

**`00_ingest_report.txt`** – plain-text log of what was read, matched and rejected.

**`00_method_map.csv`** – one row per survey × element.
`source_column` original column name · `method` analytical method · `unit_reported` unit in the source file · `unit_factor_to_mg_per_kg` multiplier applied · `unit` unit after conversion (mg/kg) · `lod_reported` detection limit (mg/kg) · `lod_distinct_values` number of distinct limits in the column · `censored_n` non-detects (count) · `censored_pct` non-detects (%).

**`00_shared_elements.csv`** – the 44 elements reported by all three surveys.
`<SURVEY>_lod` limit (mg/kg) · `<SURVEY>_censored_pct` (%) · `lod_ratio_max_min` highest over lowest limit.

**`00_gemas_lod_recovery.csv`** – GEMAS ships non-detects already substituted; this file records how the mask was reconstructed.
`spike_value` the repeated substituted value (mg/kg) · `lod_recovered` implied limit = 2 × spike (mg/kg) · `share_at_spike` fraction of rows at the spike · `repeats_at_spike` rows at the spike · `runner_up_repeats` rows at the next most common value · `dominance_ratio` the two counts divided · `values_below_spike` measured values below the spike (count; 0 expected) · `verified_against_published_lod` status of a manual check.

## 01 – detection-limit audit (`01_audit.py`)

**`01_audit_report.txt`** – verdicts for E0a and E1c.

**`01_lod_table.csv`** – survey × element.
`n_rows`, `n_measured`, `n_censored`, `n_missing` (counts) · `censored_pct` (%) · `lod` (mg/kg) · `lod_distinct_values` · `min_measured`, `median_measured` (mg/kg) · `flag_convention` how the source marks a non-detect.

**`01_lod_ratio.csv`** (also `tables/table_2_detection_limit_ratios.csv`, divergent rows only) – per element.
`lod_<SURVEY>` (mg/kg) · `censored_pct_<SURVEY>` (%) · `lowest_lod_survey`, `highest_lod_survey` · `lod_ratio` highest/lowest · `surveys_compared` (count) · `divergent` ratio ≥ 2.

**`01_discordant_pairs.csv`** – NGSA samples analysed by two methods, one row per element × method pair.
`method_a`, `method_b` · `lod_a`, `lod_b` (mg/kg) · `lod_ratio` · `n_rows` · `n_censored_a`, `n_censored_b` · `n_a_censored_b_measured`, `n_b_censored_a_measured` · `n_discordant` censored by one method and measured by the other · `discordant_pct` (%) · `n_both_measured` · `n_agreement_global`, `spearman_rho_global`, `median_log10_ratio_global` agreement over all jointly measured samples (ρ; log10 of a ratio) · `n_agreement_near_limit`, `spearman_rho`, `median_log10_ratio` the same within the near-limit band · `comparable` methods agree where both quantify · `n_below_censoring_lod`, `n_above_censoring_lod` discordant values below/above the censoring method's limit · `threshold_consistent_pct` (%) · `median_value_over_lod` median of measured value ÷ censoring limit · `directionality` share of discordance in the dominant direction (0.5–1).

**`01_discordant_examples.csv`** – one row per discordant sample.
`censored_under`, `quantified_under` methods · `sample_id`, `site_id` · `quantified_value` (mg/kg) · `lod_of_censoring_method` (mg/kg) · `below_censoring_lod` · `pair_comparable`.

**`E0a-gate-result.md`**, **`E0a-PWGD-version-finding.md`** – written notes on the E0a gate and on the produced-waters database versions.

## E0b – dose-response simulation (`02_simulate.py`)

Three synthetic surveys drawn from one process (1,200 rows each, 20 elements); only censoring differs. Target: log concentration of element 0.

**`E0b_raw_runs.csv`** – one row per repetition (100 per disparity, 20 disparities).
`rep` · `disparity` · `auc_mask` one-vs-rest AUC of the mask predicting survey · `r2_within` random split inside one survey · `r2_loso` · `r2_loso_mask` with mask features · `mask_gain` = `r2_loso_mask` − `r2_loso` · `r2_pooled`, `r2_pooled_mask` pooled random split of the same size · `mask_gain_pooled` · `inflation` = `r2_pooled` − `r2_loso` · `censor_rate`.

**`E0b_partial_runs.csv`** – append-only checkpoint of the same rows; identical content to `E0b_raw_runs.csv` at higher printed precision.

**`E0b_dose_response.csv`** – per disparity: every metric above as median, `_mean`, `_lo`, `_hi`, plus `n_reps`. **`E0b_summary.txt`** – verdict.

**`E0b_v1_*`** – first version of the simulation, before the pooled arm was added (superseded; kept for the record; same column meanings).

## E0c – spatially structured simulation (`02b_simulate_spatial_blocking.py`)

Surveys are 100 × 100 regions with a spatial field; spatial blocks are 25 wide.

**`E0c_raw_runs.csv`** – `rep`, `disparity` · `r2_within_random`, `r2_within_blocked` inside one survey · `spatial_optimism` their difference (positive control) · `r2_pooled`, `r2_blocked`, `r2_loso` · `inflation` · `blocking_recovers` · `censor_rate`.

**`E0c_dose_response.csv`** – per disparity: medians with `_lo`/`_hi`, `n_reps`, `recovered_pct` = 100 × `blocking_recovers` ÷ `inflation` (%). **`E0c_summary.txt`** – verdict.

## E0d – block-size sweep (`02c_simulate_block_size_sweep.py`)

Same generator and seeds as E0c (block size 25 reproduces E0c to < 1e-6). Block sizes 10, 25, 50, 75 against a survey width of 100; disparities 0, 0.5, 0.95; 100 repetitions each.

**`E0d_raw_runs.csv`** – `rep`, `disparity`, `r2_pooled`, `r2_loso`, `inflation`, `censor_rate`; then for each block size *b*: `r2_blocked_b<b>` · `recovers_b<b>` = `r2_pooled` − `r2_blocked_b<b>` · `test_rows_b<b>` rows in the test fold (count) · `test_surveys_b<b>` surveys present in the test fold (count).

**`E0d_by_block_size.csv`** – disparity × block size: `n_reps` · `recovers`, `recovers_lo`, `recovers_hi` · `inflation`, `inflation_lo`, `inflation_hi` · `share_of_gap_pct` = 100 × `recovers` ÷ `inflation` (%) · `median_test_surveys`, `median_test_rows`.

**`E0d_summary.txt`** – reproduction check, the table above, and the censoring-attributable part (disparity 0.95 minus disparity 0).

## 03 – the mask as an identity channel (`03_masks.py`)

**`03_mask_report.txt`** – verdicts for E1a, E1b, E1d.

**`03_mask_identity.csv`** – one row per experiment × classifier (`majority_class`, `logistic`, `gradient_boosting`).
`experiment` E1a mask density / E1b full mask / E1d survival indicator with *k* features / NULL permuted labels · `description` · `n_features` · `no_information_rate` · `balanced_accuracy`, `macro_f1`, `kappa` and their `_sd` across folds.

**`03_confusion_<experiment>_<model>.csv`** (24 files) – confusion matrix (`E1d_survival_<model>` without *k* is from an earlier run, superseded by the `_k5`–`_k12` files); rows `true_<SURVEY>`, columns `pred_<SURVEY>`; cells are sample counts.

**`03_element_importance.csv`** – `max_abs_coefficient` largest absolute logistic coefficient across survey classes for that element's mask column (dimensionless) · `pooled_censoring_rate` (fraction).

**`03_survival_by_survey.csv`** – complete-case survival when the *k* most-censored elements are required. `k_features` · `n` · `retained` (count) · `retention_pct` (%) · `feature_set`.

**`03_survival_random_subsets.csv`** – 200 random feature sets per *k*. `draw` · `balanced_accuracy` of survival predicting survey · `balanced_accuracy_normalised` rescaled to the ceiling a one-bit feature can reach (0 = chance, 1 = ceiling) · `_null` versions with shuffled survey labels · `retention_disparity` highest survey retention ÷ lowest (inf if a survey is wiped out) · `retention_pct_lowest_survey`, `retention_pct_highest_survey`, `retention_pct_pooled`, `retention_pct_<SURVEY>` (%).

**`03_survival_by_survey`**, **`03_survival_random_subsets`** feed `tables/table_3_identity_channel.csv`.

## 04 – transform (`04_transform.py`)

**`04_transform_report.txt`** – pooled composition and the frozen log-ratio basis.

## 05 – regimes and variable screen (`05_regimes.py`)

**`05_regimes_report.txt`** – summary.

**`05_common_floor.csv`** (also `tables/table_6_supporting_common_floors.csv`, elements with a floor) – `lod_<SURVEY>` (mg/kg) · `common_floor` highest limit across surveys (mg/kg) · `n_surveys_with_limit`.

**`05_common_floor_cost.csv`** (also `tables/table_6_correction_cost.csv`) – `censored_pct_before`, `censored_pct_after` (%) · `values_newly_censored` resolved values lost to the floor (count).

**`05_signal_to_noise.csv`** – Engle and Brunner (2019) screen, *s* = U + DL/3 with U = 0. `median_measured` (mg/kg) · `detection_limit` (mg/kg) · `noise_s` = DL/3 (mg/kg) · `signal_to_noise` median ÷ *s* (inf when no limit is known) · `uncertainty_that_drops_it` the U at which S/N falls below 0.5 (mg/kg) · `limit_known` · `retained`.

**`05_screen_uncertainty_thresholds.csv`** – `first_drop_at_uncertainty`, `last_drop_at_uncertainty` U at which the first and last survey drop the element (mg/kg) · `surveys_that_never_drop_it` (count) · `diverges` surveys disagree over a range of U.

## 06 – models (`06_models.py`)

**`06_models_report.txt`** – task definition and measured cost of the grid.

**`06_model_smoke.csv`** – wiring check on one target. `n_features` · `r2_loso_median` · `r2_holdout_<SURVEY>` R² with that survey held out · `seconds_for_3_fits` wall time (s).

## 07 – validation (`07_pipeline_selftest.py`, `07_validate.py`)

**`07_pipeline_selftest.csv` / `.txt`** – `check` · `result` PASS/FAIL · `detail`.

**`07_spatial_blocks.csv`** – per survey: `n_covariates_fitted` variograms fitted · `range_km_median`, `range_km_min`, `range_km_max` variogram range (km) · `n_blocks` spatial blocks (count).

**`07_validation_folds.csv`** – one row per target × regime × representation × model × protocol × fold. `fold` (`fold_k` or `holdout_<SURVEY>`) · `n_train`, `n_test`, `n_scored` (counts; `n_scored` excludes censored targets) · `r2`.

**`07_validation_summary.csv`** – per target and arm: `random`, `blocked`, `loso` R² pooled over folds · `inflation_random_minus_loso` · `inflation_blocked_minus_loso`.

**`07_area_of_applicability.csv`** – Meyer and Pebesma (2021), primary arm, leave-one-survey-out. `fold` · `pct_inside_aoa` fraction of test rows inside the area of applicability (0–1) · `median_dissimilarity` dissimilarity index (dimensionless).

**`07_validate_report.txt`** – summary.

## 08 – statistics (`08_stats.py`)

Medians are across the 44 target elements; intervals are element-level bootstrap.

**`08_scores_per_element_full_precision.csv`** – `protocol`, `r2`, `n_folds`, `n_scored` per target and arm.

**`08_interval_by_arm.csv`** (+ `_full_precision`) – `protocol` · `n_elements` · `r2_median`, `ci_low`, `ci_high`.

**`08_inflation_by_arm.csv`** (+ `_full_precision`) – `inflation_median`, `ci_low`, `ci_high` · `blocking_recovers_median`, `blocking_ci_low`, `blocking_ci_high`.

**`08_inflation_by_divergence.csv`** – elements with divergent (ratio ≥ 2) vs agreeing limits. `n_divergent`, `n_agreeing` · `inflation_divergent`, `inflation_agreeing` with CIs · `excess_attributable_to_limits` difference of the two medians · `mann_whitney_p`.

**`08_inflation_vs_lod_ratio.csv`** – per element and arm: `lod_ratio`, `random`, `blocked`, `loso` R², `inflation_random_minus_loso`.

**`08_paired_tests.csv`** – Wilcoxon signed-rank across elements. `arm_a`, `arm_b` (`regime/representation`) · `median_difference` (a − b, R²) with `ci_low`, `ci_high` · `wilcoxon_statistic` · `p_value` · `p_value_bh`.

**`08_stats_report.txt`** – all of the above, plus the falsification test.

## 09 – tables and figure data (`09_report.py`)

**`09_report.txt`** – the paper's numbers in one place.

`tables/table_1_surveys.csv` – `n_samples`, `n_elements`, `elements_with_censoring` (counts) · `censored_cells_pct` (%) · lowest/highest censored element and its rate (%) · `flag_convention`.
`tables/table_2_detection_limit_ratios.csv` – see `01_lod_ratio.csv`.
`tables/table_3_identity_channel.csv` – see `03_mask_identity.csv`; `arm` labels each row as finding, ceiling or null.
`tables/table_4_performance_by_protocol.csv` – formatted text "median [low, high]" R² per protocol.
`tables/table_5_inflation_and_blocking.csv` – formatted inflation and blocking recovery; `pct_of_inflation_recovered` (%).
`tables/table_6_*` – see `05_common_floor*`.

`figure_data/figure_2_inflation_vs_lod_ratio.csv` and `figure_data/figure_3_protocol_comparison.csv` – written before the figures were renumbered; their content is now Figure 3 and Figure 2 respectively. Use `figures/fig*_data.csv` for the published figures.

## figures/ (`03_figure_dose_response.py`, `10_figures.py`)

`fig1_dose_response.(pdf|png)` + `fig1_dose_response_data.csv` – E0b medians: `auc_mask` with `_lo`/`_hi`, `r2_within`, `r2_pooled`, `r2_loso`, `inflation` with `_lo`/`_hi`, by `disparity`.
`fig2_protocol_comparison.(pdf|png)` + `fig2_data.csv` – `r2_median`, `ci_low`, `ci_high` per arm and protocol; `arm` is the plot label.
`fig3_inflation_vs_detection_limit_ratio.(pdf|png)` + `fig3_data.csv` – per element: `lod_ratio`, R² under each protocol, `inflation_random_minus_loso`; `is_primary_arm`.
