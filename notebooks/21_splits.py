# Databricks notebook source
# MAGIC %md
# MAGIC # 21 · Train / validation / test splits for the three experiments
# MAGIC **Owner: Pruthvi (pbira2)** · Reads `features` → writes `model_input` and `split_summary`
# MAGIC
# MAGIC | Experiment | Train / validation | Test | Question it answers |
# MAGIC |---|---|---|---|
# MAGIC | A_real_holdout | real, random 70% / 15% | real, other 15% | How well do the models detect fraud? |
# MAGIC | B_real_to_synthetic | real, random 85% / 15% | synthetic month 1 | Do they still work on data with different behaviour? |
# MAGIC | C_month1_to_month2 | synthetic month 1, 85% / 15% | synthetic month 2 | Do they still work next month? |
# MAGIC
# MAGIC Splits are made **before** any model sees the data. Thresholds are later chosen on validation only.

# COMMAND ----------

# MAGIC %run ./01_config

# COMMAND ----------

with timed("splits"):
    features = read_table(FEATURES_TABLE)
    u = F.col("u")
    is_real = F.col("source") == "real"
    is_m1 = (F.col("source") == "synthetic") & (F.col("month") == 1)
    is_m2 = (F.col("source") == "synthetic") & (F.col("month") == 2)
    model_input = (
        features.withColumn("u", F.rand(SEED))    # one random number per row, stored so splits never change
        .withColumn("split_A", F.when(is_real & (u < 0.70), "train")
                               .when(is_real & (u < 0.85), "val").when(is_real, "test"))
        .withColumn("split_B", F.when(is_real & (u < 0.85), "train").when(is_real, "val")
                               .when(is_m1, "test"))
        .withColumn("split_C", F.when(is_m1 & (u < 0.85), "train").when(is_m1, "val")
                               .when(is_m2, "test"))
    )
    write_table(model_input, MODEL_INPUT_TABLE, partition_by=["source", "month"])
    model_input = read_table(MODEL_INPUT_TABLE)

# COMMAND ----------

# MAGIC %md ## Split summary and checks

# COMMAND ----------

with timed("summary"):
    parts = []
    for exp in EXPERIMENTS:
        col = split_col(exp)
        parts.append(model_input.filter(F.col(col).isNotNull()).groupBy(F.col(col).alias("split"))
                     .agg(F.count("*").alias("rows"), F.sum(LABEL).alias("frauds"))
                     .withColumn("experiment", F.lit(exp)))
    summary = parts[0]
    for p in parts[1:]:
        summary = summary.unionByName(p)
    summary = (summary.withColumn("fraud_rate", F.col("frauds") / F.col("rows"))
               .select("experiment", "split", "rows", "frauds", "fraud_rate"))
    write_table(summary, SPLIT_SUMMARY_TABLE)
rows = read_table(SPLIT_SUMMARY_TABLE).collect()
display(read_table(SPLIT_SUMMARY_TABLE).orderBy("experiment", "split"))

problems = []
for exp in EXPERIMENTS:
    got = {r["split"]: r for r in rows if r["experiment"] == exp}
    for s in ("train", "val", "test"):
        if s not in got:
            problems.append(f"{exp}: no {s} rows")
        elif got[s]["frauds"] == 0:
            problems.append(f"{exp}: {s} has no fraud")
print("split checks:", "OK" if not problems else problems)
log_run("21_splits", model_input.count(), {"problems": problems})
