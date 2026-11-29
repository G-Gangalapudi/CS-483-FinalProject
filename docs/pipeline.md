# Pipeline

All processing runs as Databricks notebooks in `notebooks/` on serverless compute. Each notebook loads the shared
settings with `%run ./01_config`; tables live in `workspace.cs483_fraud`. Run them in this order:

| # | Notebook | Owner | Reads | Writes |
|---|---|---|---|---|
| 0 | `00_environment_check` | Joel | raw files in the volume | `transactions_raw`, `access_log`, `environment_check_runs` |
| 1 | `10_ingest_clean` | Ritesh | `transactions_raw` | `transactions_clean`, `data_quality_checks` |
| 2 | `11_eda` | Ritesh | `transactions_clean` | `eda_*` |
| 3 | `20_features` | Pruthvi | `transactions_clean` | `features`, `leakage_audit` |
| 4 | `21_splits` | Pruthvi | `features` | `model_input`, `split_summary` |
| 5 | `30_train_models` | Joel | `model_input` | `predictions`, `model_runs`, `feature_importance` |
| 6 | `31_scalability` | Ritesh | `model_input` | `scalability_results` |
| 7 | `40_evaluate` | Gnana | `predictions`, `model_runs` | `metrics`, `pr_curves`, `error_analysis` |
| 8 | `41_streaming` | Pruthvi | `transactions_clean`, `model_runs`, `metrics` | `stream_arrivals`, `stream_scores`, `stream_rounds` |

Helper notebooks (no tables): `01_config` (Gnana: settings, table names, helpers), `02_feature_functions`
(Pruthvi: feature code shared by 20 and 41), `03_model_functions` (Joel: pipeline code shared by 30, 31, 41).
Every notebook appends a row to `pipeline_log` (who, when, step timings).

## Experiments

| Experiment | Train / validation | Test | Question |
|---|---|---|---|
| `A_real_holdout` | real data, random 70% / 15% | real, other 15% | How well do the models detect fraud? |
| `B_real_to_synthetic` | real, 85% / 15% | synthetic month 1 | Do they work on data with different behaviour? |
| `C_month1_to_month2` | synthetic month 1, 85% / 15% | synthetic month 2 | Do they work next month? |

## Feature sets

| Set | Columns |
|---|---|
| `full` | amount, log_amount, hour_of_day, day_of_week, dest_is_merchant, the four balance columns, amount_to_orig_balance, orig_emptied, dest_balances_zero, error_balance_orig, error_balance_dest, one-hot type |
| `no_balance` | `full` without anything derived from balances (Kaggle warns balance columns are unreliable for fraud rows) |
| `full_history` | `full` + per-account history from earlier transactions (dest_prior_count, dest_prior_amount, orig_prior_count) |

## Model runs (`RUNS` in `01_config`)

A × {LR, RF} × full · A × {LR, RF} × no_balance · A × RF × full_history · B × {LR, RF} × full · C × {LR, RF} × full: 9 runs.
LR: class-weighted, standardised features. RF: 50 trees, depth 8, class-weighted.

## Evaluation

PR-AUC (main metric), ROC-AUC, and at two thresholds chosen on validation (best F1; lowest threshold with false-positive
rate ≤ 0.1%): precision, recall, F1, false alarms per 100,000 legitimate transactions. Baseline: "predict legit for everything".

## Serverless rules

No `cache()`/`persist()`, no `spark.sparkContext`, no RDDs; intermediate results are written to tables. Streaming uses
`trigger(availableNow=True)`. Environment version 4 or later is required for `pyspark.ml`.
