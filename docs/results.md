# Results

> Fill every `⟨…⟩` from the tables named in each section (Catalog → `workspace` → `cs483_fraud`, or the SQL Editor).
> Numbers only from the tables; no estimates.

## 1. Data (from `eda_overview`, `data_quality_checks`)

| Source | Month | Transactions | Frauds | Fraud rate |
|---|---|---|---|---|
| real | 1 | 6,362,620 | 8,213 | 0.129% |
| synthetic | 1 | 3,181,310 | 4,106 | 0.129% |
| synthetic | 2 | 3,181,310 | 4,106 | 0.129% |

Quality checks: ⟨number⟩/⟨number⟩ OK (`data_quality_checks`).

## 2. Model performance on test (from `metrics`, threshold_strategy = `max_f1`)

```sql
SELECT experiment, model, feature_set, round(pr_auc,4) pr_auc, round(precision,3) precision, round(recall,3) recall,
       round(false_alarms_per_100k,1) false_alarms_per_100k
FROM workspace.cs483_fraud.metrics WHERE threshold_strategy IN ('max_f1','-') ORDER BY experiment, pr_auc DESC;
```

| Experiment | Model | Features | PR-AUC | Precision | Recall | False alarms / 100k |
|---|---|---|---|---|---|---|
| ⟨paste rows⟩ | | | | | | |

## 3. Keeping false positives low (threshold with FPR ≤ 0.1%)

```sql
SELECT experiment, model, feature_set, round(recall,3) recall, round(precision,3) precision, fp
FROM workspace.cs483_fraud.metrics WHERE threshold_strategy LIKE 'fpr_le%' ORDER BY experiment, recall DESC;
```

⟨table + two sentences: at ≤ 0.1% false-positive rate, the best model catches ⟨x⟩% of fraud.⟩

## 4. Do balance columns matter? (`no_balance` vs `full`, experiment A)

⟨PR-AUC full vs no_balance for each model, from section 2; two sentences.⟩

## 5. Generalisation (experiments B and C)

⟨PR-AUC of A vs B vs C for each model; two sentences on what changes when the data's behaviour (B) or the month (C) changes.⟩

## 6. Scalability (from `scalability_results`)

⟨table rows/time/val PR-AUC per fraction and model; one sentence on how time grows with rows.⟩

## 7. Streaming month 2 (from `stream_rounds`)

⟨table: round, rows, ingest_seconds, score_seconds, rows_per_second, caught/frauds, false_alarms; one sentence on throughput.⟩

## 8. Limitations

- All data is simulated (PaySim is calibrated on real logs; our synthetic data on PaySim).
- PaySim fraud almost always drains the account, so scores with balance columns are likely optimistic.
- Serverless compute does not let us vary cores; scalability is measured over data size.
