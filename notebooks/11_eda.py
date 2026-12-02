# Databricks notebook source
# MAGIC %md
# MAGIC # 11 · Exploratory data analysis and risk patterns
# MAGIC **Owner: Ritesh (ranne3)** · Reads `transactions_clean` → writes `eda_*` tables (used by the dashboard)
# MAGIC
# MAGIC Every result is an aggregate computed in Spark; only small summary tables are collected, so this
# MAGIC scales to the full 12.7M rows. Each table is broken down by `source`, so real vs synthetic is visible.

# COMMAND ----------

# MAGIC %run ./01_config

# COMMAND ----------

clean = read_table(CLEAN_TABLE)
fraud_rate = lambda: (F.sum(LABEL) / F.count("*")).alias("fraud_rate")
tables = {}

# COMMAND ----------

# MAGIC %md ## Overview per source and month

# COMMAND ----------

with timed("overview"):
    tables["overview"] = clean.groupBy("source", "month").agg(
        F.count("*").alias("transactions"), F.sum(LABEL).alias("frauds"), fraud_rate(),
        F.sum("isFlaggedFraud").alias("flagged"),
        F.min("step").alias("first_step"), F.max("step").alias("last_step"),
        F.countDistinct("nameOrig").alias("distinct_senders"),
        F.countDistinct("nameDest").alias("distinct_recipients"),
        F.round(F.sum("amount"), 2).alias("total_amount"),
    ).withColumn("transactions_per_sender", F.col("transactions") / F.col("distinct_senders")).orderBy("source", "month")
display(tables["overview"])

# COMMAND ----------

# MAGIC %md ## Where fraud happens: type, hour, amount

# COMMAND ----------

with timed("breakdowns"):
    tables["fraud_by_type"] = (clean.groupBy("source", "type")
                               .agg(F.count("*").alias("transactions"), F.sum(LABEL).alias("frauds"), fraud_rate())
                               .orderBy("source", F.desc("fraud_rate")))
    tables["fraud_by_hour"] = (clean.withColumn("hour_of_day", ((F.col("step") - 1) % 24))
                               .groupBy("source", "hour_of_day")
                               .agg(F.count("*").alias("transactions"), F.sum(LABEL).alias("frauds"), fraud_rate())
                               .orderBy("source", "hour_of_day"))
    tables["fraud_by_amount"] = (clean.withColumn("amount_bucket", amount_bucket())
                                 .groupBy("source", "amount_bucket")
                                 .agg(F.count("*").alias("transactions"), F.sum(LABEL).alias("frauds"), fraud_rate())
                                 .withColumn("bucket_order",
                                             F.array_position(F.array(*[F.lit(b) for b in AMOUNT_BUCKET_ORDER]),
                                                              F.col("amount_bucket")))
                                 .orderBy("source", "bucket_order"))
    tables["daily_volume"] = (clean.groupBy("source", "month", "day")
                              .agg(F.count("*").alias("transactions"), F.sum(LABEL).alias("frauds"))
                              .orderBy("source", "day"))
display(tables["fraud_by_type"])

# COMMAND ----------

# MAGIC %md ## Does the sender's account get emptied? (the main fraud signature in PaySim)

# COMMAND ----------

with timed("emptied"):
    tables["fraud_by_emptied"] = (
        clean.filter(F.col("type").isin("TRANSFER", "CASH_OUT"))
        .withColumn("orig_emptied", (F.col("oldbalanceOrg") > 0) & (F.col("newbalanceOrig") == 0))
        .groupBy("source", "type", "orig_emptied")
        .agg(F.count("*").alias("transactions"), F.sum(LABEL).alias("frauds"), fraud_rate())
        .orderBy("source", "type", "orig_emptied"))
display(tables["fraud_by_emptied"])

# COMMAND ----------

# MAGIC %md ## Quality flags: how common among frauds vs legitimate transactions?

# COMMAND ----------

FLAGS = ["flag_zero_amount", "flag_overdraft", "flag_orig_balance_mismatch",
         "flag_dest_info_missing", "flag_dest_balances_zero"]
with timed("flags"):
    stacked = clean.select("source", LABEL, F.explode(F.array(*[
        F.struct(F.lit(f).alias("flag"), F.col(f).cast("int").alias("on")) for f in FLAGS])).alias("x"))
    tables["flags_vs_fraud"] = (stacked.groupBy("source", "x.flag")
                                .pivot(LABEL, [0, 1]).agg(F.avg("x.on"))
                                .withColumnRenamed("0", "rate_in_legit").withColumnRenamed("1", "rate_in_fraud")
                                .orderBy("source", "flag"))
display(tables["flags_vs_fraud"])

# COMMAND ----------

# MAGIC %md ## Amount distribution: fraud vs legitimate

# COMMAND ----------

with timed("amounts"):
    tables["amount_stats"] = (clean.groupBy("source", LABEL).agg(
        F.count("*").alias("transactions"), F.avg("amount").alias("mean"),
        *[F.percentile_approx("amount", q).alias(f"p{int(q * 100)}") for q in (0.1, 0.5, 0.9, 0.99)],
        F.max("amount").alias("max")).orderBy("source", LABEL))
display(tables["amount_stats"])

# COMMAND ----------

with timed("write"):
    for name, df in tables.items():
        write_table(df, EDA_PREFIX + name)
print("written:", ", ".join(T(EDA_PREFIX + n) for n in tables))
log_run("11_eda", None, {"tables": list(tables)})
