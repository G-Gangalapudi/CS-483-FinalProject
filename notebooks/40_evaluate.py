# Databricks notebook source
# MAGIC %md
# MAGIC # 40 · Evaluate models (beyond accuracy)
# MAGIC **Owner: Gnana (ggang4)** · Reads `predictions`, `model_runs` → writes `metrics`, `pr_curves`, `error_analysis`
# MAGIC
# MAGIC For every run:
# MAGIC 1. **Ranking quality** on test: PR-AUC (main metric; random = fraud rate ≈ 0.0013) and ROC-AUC.
# MAGIC 2. **Pick thresholds on validation only:** (a) the one with the best F1, (b) the lowest one that keeps
# MAGIC    the false-positive rate ≤ 0.1% (`TARGET_FPR`): "keep false alarms low".
# MAGIC 3. **Apply them to test:** precision, recall, F1, FPR, false alarms per 100k, confusion counts.
# MAGIC 4. **Error analysis:** where misses and false alarms happen (type × amount).
# MAGIC
# MAGIC Curves are built in Spark by grouping probabilities into 1,000 bins, so only ~1,000 rows per run reach
# MAGIC the driver no matter how large the test set is.

# COMMAND ----------

# MAGIC %run ./01_config

# COMMAND ----------

import numpy as np
from pyspark.ml.evaluation import BinaryClassificationEvaluator

BINS = 1000
preds = read_table(PREDICTIONS_TABLE)
runs = read_table(MODEL_RUNS_TABLE).select("run_id", "experiment", "model", "feature_set").collect()
evaluator = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="p_fraud")


def binned_curve(df):
    """Precision/recall/FPR at thresholds 0.000, 0.001, ... 0.999 (predict fraud if p >= threshold)."""
    pdf = (df.withColumn("bin", F.least(F.floor(F.col("p_fraud") * BINS), F.lit(BINS - 1)).cast("int"))
           .groupBy("bin").agg(F.sum(LABEL).alias("pos"), F.sum(1 - F.col(LABEL)).alias("neg"))
           .toPandas().set_index("bin").reindex(range(BINS), fill_value=0).sort_index(ascending=False))
    tp, fp = pdf["pos"].cumsum().to_numpy(float), pdf["neg"].cumsum().to_numpy(float)
    P, N = pdf["pos"].sum(), pdf["neg"].sum()
    precision = np.divide(tp, tp + fp, out=np.ones_like(tp), where=(tp + fp) > 0)
    recall = tp / P if P else np.zeros_like(tp)
    fpr = fp / N if N else np.zeros_like(fp)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    return {"threshold": (pdf.index.to_numpy() / BINS).tolist(), "precision": precision.tolist(),
            "recall": recall.tolist(), "fpr": fpr.tolist(), "f1": f1.tolist()}


def pick_thresholds(curve):
    best_f1 = curve["threshold"][int(np.argmax(curve["f1"]))]
    ok = [t for t, f in zip(curve["threshold"], curve["fpr"]) if f <= TARGET_FPR]
    return {"max_f1": float(best_f1), f"fpr_le_{TARGET_FPR}": float(min(ok)) if ok else 1.0}


def confusion(df, threshold):
    pred = (F.col("p_fraud") >= threshold).cast("int")
    r = df.agg(F.sum(pred * F.col(LABEL)).alias("tp"), F.sum(pred * (1 - F.col(LABEL))).alias("fp"),
               F.sum((1 - pred) * F.col(LABEL)).alias("fn"), F.sum((1 - pred) * (1 - F.col(LABEL))).alias("tn")).first()
    return {k: int(r[k] or 0) for k in ("tp", "fp", "fn", "tn")}


def rates(cm):
    tp, fp, fn, tn = cm["tp"], cm["fp"], cm["fn"], cm["tn"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0, "false_alarms_per_100k": 1e5 * fp / max(fp + tn, 1),
            "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1)}

# COMMAND ----------

# MAGIC %md ## Evaluate every run

# COMMAND ----------

metric_rows, curve_rows, error_parts = [], [], []
with timed("evaluate"):
    for run in runs:
        rid = run["run_id"]
        p = preds.filter(F.col("run_id") == rid)
        val, test = p.filter(F.col("split") == "val"), p.filter(F.col("split") == "test")
        thresholds = pick_thresholds(binned_curve(val))
        pr_auc = evaluator.setMetricName("areaUnderPR").evaluate(test)
        roc_auc = evaluator.setMetricName("areaUnderROC").evaluate(test)
        val_pr_auc = evaluator.setMetricName("areaUnderPR").evaluate(val)
        for strategy, t in thresholds.items():
            cm = confusion(test, t)
            metric_rows.append((rid, run["experiment"], run["model"], run["feature_set"], strategy, t,
                                pr_auc, roc_auc, val_pr_auc, *rates(cm).values(), *cm.values()))
        curve = binned_curve(test)
        curve_rows += [(rid, *vals) for vals in zip(curve["threshold"], curve["precision"], curve["recall"],
                                                     curve["fpr"], curve["f1"])]
        t = thresholds["max_f1"]
        outcome = (F.when((F.col("p_fraud") >= t) & (F.col(LABEL) == 1), "TP")
                   .when((F.col("p_fraud") >= t) & (F.col(LABEL) == 0), "FP")
                   .when(F.col(LABEL) == 1, "FN").otherwise("TN"))
        error_parts.append(test.withColumn("outcome", outcome).filter(F.col("outcome") != "TN")
                           .withColumn("amount_bucket", amount_bucket())
                           .groupBy("outcome", "type", "amount_bucket").count()
                           .withColumn("run_id", F.lit(rid)))
        print(f"{rid:<45} PR-AUC {pr_auc:.4f} · thresholds {thresholds}")

    # "Predict legit for everything" baseline, per experiment: high accuracy, zero recall
    for exp in sorted({r["experiment"] for r in runs}):
        first = next(r["run_id"] for r in runs if r["experiment"] == exp)
        test = preds.filter((F.col("run_id") == first) & (F.col("split") == "test"))
        n, pos = test.agg(F.count("*"), F.sum(LABEL)).first()
        cm = {"tp": 0, "fp": 0, "fn": int(pos), "tn": int(n - pos)}
        metric_rows.append((f"{exp.split('_')[0]}__all_legit_baseline", exp, "all_legit_baseline", "-", "-", 1.0,
                            float(pos / n), 0.5, None, *rates(cm).values(), *cm.values()))

METRIC_SCHEMA = ("run_id STRING, experiment STRING, model STRING, feature_set STRING, threshold_strategy STRING, "
                 "threshold DOUBLE, pr_auc DOUBLE, roc_auc DOUBLE, val_pr_auc DOUBLE, precision DOUBLE, "
                 "recall DOUBLE, f1 DOUBLE, fpr DOUBLE, false_alarms_per_100k DOUBLE, accuracy DOUBLE, "
                 "tp BIGINT, fp BIGINT, fn BIGINT, tn BIGINT")
write_table(spark.createDataFrame(metric_rows, METRIC_SCHEMA), METRICS_TABLE)
write_table(spark.createDataFrame(curve_rows, "run_id STRING, threshold DOUBLE, precision DOUBLE, recall DOUBLE, "
                                              "fpr DOUBLE, f1 DOUBLE"), CURVES_TABLE)
errors = error_parts[0]
for e in error_parts[1:]:
    errors = errors.unionByName(e)
write_table(errors, ERRORS_TABLE)

# COMMAND ----------

# MAGIC %md ## Results

# COMMAND ----------

display(read_table(METRICS_TABLE).filter(F.col("threshold_strategy").isin("max_f1", "-"))
        .select("experiment", "model", "feature_set", "pr_auc", "roc_auc", "threshold", "precision", "recall",
                "f1", "false_alarms_per_100k", "accuracy").orderBy("experiment", F.desc("pr_auc")))

# COMMAND ----------

# MAGIC %md ### At a false-positive rate of at most 0.1%: what share of fraud is caught?

# COMMAND ----------

display(read_table(METRICS_TABLE).filter(F.col("threshold_strategy").startswith("fpr_le"))
        .select("experiment", "model", "feature_set", "threshold", "recall", "precision",
                "false_alarms_per_100k", "tp", "fn", "fp").orderBy("experiment", F.desc("recall")))

# COMMAND ----------

display(read_table(ERRORS_TABLE).filter(F.col("outcome") == "FN").orderBy("run_id", F.desc("count")))
log_run("40_evaluate", None, {"runs": [r["run_id"] for r in runs]})
