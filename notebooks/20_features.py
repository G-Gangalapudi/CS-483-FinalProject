# Databricks notebook source
# MAGIC %md
# MAGIC # 20 · Feature engineering and leakage audit
# MAGIC **Owner: Pruthvi (pbira2)** · Reads `transactions_clean` → writes `features` and `leakage_audit`
# MAGIC
# MAGIC * **Row-level features** (`add_row_features`): from the transaction's own columns only.
# MAGIC * **History features** (`add_history_features`): per-account counts/sums over *earlier* transactions,
# MAGIC   computed with window functions, which needs a shuffle by account over all rows.
# MAGIC * **Leakage audit:** how well does each column predict fraud *on its own*? A near-perfect single
# MAGIC   column is a warning sign (e.g. `isFlaggedFraud`, or the balance columns Kaggle warns about).

# COMMAND ----------

# MAGIC %run ./01_config

# COMMAND ----------

# MAGIC %run ./02_feature_functions

# COMMAND ----------

# MAGIC %md ## 1. Build features

# COMMAND ----------

with timed("features"):
    clean = read_table(CLEAN_TABLE)
    feats = add_history_features(add_row_features(clean))
    keep = (["txn_id", "source", "month", "step", "day", "type", "amount", "nameOrig", "nameDest", LABEL,
             "isFlaggedFraud"] + sorted(set(sum(FEATURE_SETS.values(), []))))
    keep = list(dict.fromkeys(keep))  # unique, order kept
    write_table(feats.select(*keep), FEATURES_TABLE, partition_by=["source", "month"])
    features = read_table(FEATURES_TABLE)
    n = features.count()
print(f"{n:,} rows · columns: {features.columns}")

missing = [c for fs in FEATURE_SETS.values() for c in fs if c not in features.columns]
assert not missing, f"feature columns missing from the table: {missing}"

# COMMAND ----------

# MAGIC %md ## 2. Sanity checks on the features

# COMMAND ----------

all_features = sorted(set(sum(FEATURE_SETS.values(), [])))
with timed("feature_checks"):
    stats = features.agg(*[F.sum((F.col(c).isNull() | F.isnan(c)).cast("int")).alias(c) for c in all_features]).first()
bad = {c: stats[c] for c in all_features if stats[c]}
print("null/NaN values per feature:", bad or "none")
display(features.groupBy("source", LABEL).agg(
    *[F.round(F.avg(c), 4).alias(c) for c in ["orig_emptied", "dest_balances_zero", "dest_prior_count",
                                              "orig_prior_count", "log_amount"]]).orderBy("source", LABEL))

# COMMAND ----------

# MAGIC %md ## 3. Leakage audit (real data, 20% sample)
# MAGIC Each column is used directly as a "fraud score". PR-AUC of a random score = the fraud rate (~0.0013).

# COMMAND ----------

from pyspark.ml.evaluation import BinaryClassificationEvaluator

with timed("leakage_audit"):
    sample = features.filter(F.col("source") == "real").sample(fraction=0.2, seed=SEED)
    write_table(sample, "tmp_leakage_sample")   # serverless has no cache(): materialise once instead
    sample = read_table("tmp_leakage_sample")
    base_rate = sample.agg(F.avg(LABEL)).first()[0]
    ev = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="score", metricName="areaUnderPR")
    results = []
    for c in all_features + ["isFlaggedFraud", "step"]:
        scored = sample.select(F.col(c).cast("double").alias("score"), F.col(LABEL).cast("double").alias(LABEL))
        up = ev.evaluate(scored)
        down = ev.evaluate(scored.withColumn("score", -F.col("score")))
        best = max(up, down)
        results.append((c, float(best), "higher = fraud" if up >= down else "lower = fraud",
                        float(best / base_rate), bool(best >= 0.5)))
    drop_table("tmp_leakage_sample")
audit = spark.createDataFrame(results, "column STRING, pr_auc DOUBLE, direction STRING, "
                                       "lift_over_random DOUBLE, suspicious BOOLEAN").orderBy(F.desc("pr_auc"))
write_table(audit, LEAKAGE_TABLE)
display(read_table(LEAKAGE_TABLE).orderBy(F.desc("pr_auc")))
print(f"random-score PR-AUC (fraud rate in sample): {base_rate:.5f}")
log_run("20_features", n, {"feature_sets": {k: len(v) for k, v in FEATURE_SETS.items()}})
