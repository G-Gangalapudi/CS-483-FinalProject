# Results

## 1. Data (from `eda_overview`, `data_quality_checks`)

| Source | Month | Transactions | Frauds | Fraud rate |
|---|---|---|---|---|
| real | 1 | 6,362,620 | 8,213 | 0.129% |
| synthetic | 1 | 3,181,310 | 4,106 | 0.129% |
| synthetic | 2 | 3,181,310 | 4,106 | 0.129% |

### Ingest and quality checks

[`10_ingest_clean.py`](../notebooks/10_ingest_clean.py) checked for missing values, duplicates, invalid labels, and negative amounts. It flagged unusual balance patterns for analysis. The Databricks output shows **zero exact duplicate rows** and **12,725,240 transactions retained**. The completed Databricks notebook reported **42/42 checks OK**.

![Databricks ingest output showing zero exact duplicates, 12,725,240 rows kept, and 42 entries in the quality-check table](figures/ingest-quality-checks.png)

```sql
SELECT COUNT_IF(ok) AS checks_passed, COUNT(*) AS checks_recorded
FROM workspace.cs483_fraud.data_quality_checks;
```

### Fraud by transaction type and amount

[`11_eda.py`](../notebooks/11_eda.py) grouped the cleaned transactions by data source and transaction type, then calculated the proportion labeled as fraud. In the original PaySim data, labeled fraud appeared only in `TRANSFER` and `CASH_OUT`. The notebook also grouped transactions by amount to compare fraud rates across transaction sizes.

![Fraud rate by transaction type and data source](figures/eda-fraud-by-type.svg)

Transfers had a higher fraud rate than cash-outs in both sources. The original PaySim data recorded 4,097 fraudulent transfers and 4,116 fraudulent cash-outs. The chart omits separate zero-height bars for payment, cash-in, and debit, which had zero labeled fraud in both sources.

![Labeled fraud counts by source and month](figures/eda-fraud-count-by-source.svg)

PaySim has about twice the labeled fraud count of either synthetic month because it has twice as many rows. All three groups have a fraud rate of about 0.129%. The queries below retrieve exact transaction-type and amount-bucket aggregates.

```sql
SELECT source, type, transactions, frauds, ROUND(100 * fraud_rate, 4) AS fraud_rate_pct
FROM workspace.cs483_fraud.eda_fraud_by_type
ORDER BY source, type;
```

```sql
SELECT source, amount_bucket, transactions, frauds,
       ROUND(100 * fraud_rate, 4) AS fraud_rate_pct
FROM workspace.cs483_fraud.eda_fraud_by_amount
ORDER BY source, bucket_order;
```

### Spark execution

The following DAG was rendered from the executed Databricks query profile for the source-and-month overview in `11_eda.py`. The query completed in **5.867 seconds** wall-clock. The profile shows scans, shuffles, grouping aggregates, joins, and a final sort.

![Spark operator DAG from the completed EDA overview query](figures/eda-execution-dag.svg)

The [exported operator names and edges](figures/eda-execution-operators.json) identify the executed query and support the diagram.

## 2. Model performance on test (from `metrics`, threshold_strategy = `max_f1`)

```sql
SELECT experiment, model, feature_set, round(pr_auc,4) pr_auc, round(precision,3) precision, round(recall,3) recall,
       round(false_alarms_per_100k,1) false_alarms_per_100k
FROM workspace.cs483_fraud.metrics WHERE threshold_strategy IN ('max_f1','-') ORDER BY experiment, pr_auc DESC;
```

| Experiment | Model | Features | PR-AUC | Precision | Recall | False alarms / 100k |
|---|---|---|---|---|---|---|
| A_real_holdout | random_forest | full_history | 0.9985 | 1.000 | 0.995 | 0.0 |
| A_real_holdout | random_forest | full | 0.9981 | 1.000 | 0.994 | 0.0 |
| A_real_holdout | logistic_regression | full | 0.6476 | 0.760 | 0.709 | 28.0 |
| A_real_holdout | random_forest | no_balance | 0.2233 | 0.346 | 0.330 | 78.4 |
| A_real_holdout | logistic_regression | no_balance | 0.0178 | 0.049 | 0.093 | 227.8 |
| A_real_holdout | all_legit_baseline | - | 0.0013 | 0.000 | 0.000 | 0.0 |
| B_real_to_synthetic | random_forest | full | 0.9384 | 1.000 | 0.909 | 0.0 |
| B_real_to_synthetic | logistic_regression | full | 0.0385 | 0.039 | 0.394 | 1261.3 |
| B_real_to_synthetic | all_legit_baseline | - | 0.0013 | 0.000 | 0.000 | 0.0 |
| C_month1_to_month2 | random_forest | full | 0.9826 | 0.990 | 0.924 | 1.2 |
| C_month1_to_month2 | logistic_regression | full | 0.8085 | 0.808 | 0.894 | 27.4 |
| C_month1_to_month2 | all_legit_baseline | - | 0.0013 | 0.000 | 0.000 | 0.0 |

![Test PR-AUC by experiment and feature set](figures/ml-test-pr-auc.svg)

Random Forest had higher test PR-AUC than Logistic Regression in every matched feature-set comparison. The all-legitimate baselines are shown in the table above.

## 3. Test performance at thresholds targeting FPR ≤ 0.1% on validation

The target was 100 false alarms per 100,000 legitimate transactions on validation. The table reports the observed test results at those same thresholds.

| Experiment | Model | Features | Recall | Precision | False alarms / 100k | False alarms |
|---|---|---|---:|---:|---:|---:|
| A_real_holdout | random_forest | full_history | 0.998 | 0.542 | 105.6 | 1,006 |
| A_real_holdout | random_forest | full | 0.998 | 0.546 | 103.9 | 990 |
| A_real_holdout | logistic_regression | full | 0.827 | 0.518 | 96.8 | 922 |
| A_real_holdout | random_forest | no_balance | 0.349 | 0.298 | 103.1 | 982 |
| A_real_holdout | logistic_regression | no_balance | 0.000 | 0.000 | 0.9 | 9 |
| B_real_to_synthetic | random_forest | full | 0.947 | 0.101 | 1087.6 | 34,556 |
| B_real_to_synthetic | logistic_regression | full | 0.495 | 0.042 | 1442.3 | 45,825 |
| C_month1_to_month2 | random_forest | full | 0.995 | 0.550 | 105.0 | 3,337 |
| C_month1_to_month2 | logistic_regression | full | 0.928 | 0.531 | 106.0 | 3,369 |

Among runs that met the target on test, full-feature Logistic Regression in Experiment A had the highest recall at **82.7%**, with **96.8 false alarms per 100,000**. Full-feature Random Forest caught **94.7%** in Experiment B, but its test false-alarm rate rose to **1,087.6 per 100,000** when it transferred to the team-generated data at the validation-selected threshold.

![Observed test false alarms at the validation-selected thresholds](figures/ml-test-false-alarms.svg)

## 4. Do balance columns matter? (`no_balance` vs `full`, experiment A)

Removing balance features reduced test PR-AUC from **0.9981 to 0.2233** for Random Forest and from **0.6476 to 0.0178** for Logistic Regression. Both models relied heavily on balance information, including fields that can reflect events after the transaction in PaySim.

## 5. Generalisation (experiments B and C)

With the full feature set, Random Forest achieved test PR-AUC of **0.9981 (A), 0.9384 (B), and 0.9826 (C)**. Logistic Regression scored **0.6476 (A), 0.0385 (B), and 0.8085 (C)**.

Both models ranked fraud better on the synthetic month-to-month test than on the transfer from PaySim to team-generated data. Logistic Regression showed the larger drop from the PaySim holdout to that cross-source test.

## 6. Scalability (from `scalability_results`)

| Training fraction | Rows | Logistic Regression time (s) | Logistic Regression val. PR-AUC | Random Forest time (s) | Random Forest val. PR-AUC |
|---|---:|---:|---:|---:|---:|
| 10% | 445,262 | 16.90 | 0.6478 | 10.48 | 0.9957 |
| 25% | 1,115,133 | 16.63 | 0.6533 | 18.54 | 0.9953 |
| 50% | 2,227,353 | 19.28 | 0.6543 | 35.31 | 0.9960 |
| 100% | 4,454,410 | 27.18 | 0.6632 | 67.76 | 0.9969 |

From the smallest to largest samples, Logistic Regression fit time rose from **16.90 to 27.18 seconds** and Random Forest fit time rose from **10.48 to 67.76 seconds**. Random Forest validation PR-AUC stayed close to **0.996**.

![Fit time by training fraction and model](figures/ml-scalability-fit-time.svg)

### Spark execution during model preparation

The executed query profile below records the distributed class-count aggregation in `31_scalability.py` for the full **4,454,410-row** training sample. The pipeline uses these counts to compute class weights before fitting the models. Spark scans the materialized sample, groups rows by fraud label, and shuffles partial counts for the final aggregation. The statement took **483 ms** wall-clock. The fit times in the table above come from the notebook's separate model-fit timer.

![Spark execution DAG for the full-size training sample class counts](figures/ml-class-counts-dag.svg)

The [exported operator names and edges](figures/ml-class-counts-operators.json) record the exact query ID and dependencies.

## 7. Streaming month 2 (from `stream_rounds`)

We replayed synthetic month 2 in five rounds. The published chart reports the transaction counts and false alarms below.

| Round | Days | Transactions | False alarms |
|---|---|---:|---:|
| 1 | 31–37 | 616,909 | 13 |
| 2 | 38–44 | 717,270 | 10 |
| 3 | 45–51 | 716,516 | 7 |
| 4 | 52–58 | 717,506 | 8 |
| 5 | 59–62 | 413,109 | 1 |
| **Total** | | **3,181,310** | **39** |

The chart shows fraud caught per round as bars. For exact fraud counts, ingest and scoring times, and throughput, query the Databricks results table:

```sql
SELECT round, rows, ingest_seconds, score_seconds, rows_per_second,
       caught, frauds, false_alarms
FROM workspace.cs483_fraud.stream_rounds
ORDER BY round;
```

## 8. Limitations

- All data is simulated (PaySim is calibrated on real logs; our synthetic data on PaySim).
- PaySim fraud almost always drains the account, so scores with balance columns are likely optimistic.
- Serverless compute does not let us vary cores; scalability is measured over data size.
