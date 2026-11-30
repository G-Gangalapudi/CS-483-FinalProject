# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Feature functions
# MAGIC **Owner: Pruthvi (pbira2)** · Loaded with `%run ./02_feature_functions` by `20_features` and `41_streaming`
# MAGIC
# MAGIC Feature definitions live here once, so batch training (20) and streaming scoring (41) compute
# MAGIC exactly the same columns. Column lists per feature set are in `01_config` (`FEATURE_SETS`).

# COMMAND ----------

from pyspark.sql import Window
from pyspark.sql import functions as F


def add_row_features(df):
    """Features that use only the transaction's own row, so they can be computed on a stream,
    and nothing from other rows (or the label) can leak in."""
    return (
        df.withColumn("hour_of_day", ((F.col("step") - 1) % 24).cast("double"))
        .withColumn("day_of_week", ((((F.col("step") - 1) / 24).cast("int")) % 7).cast("double"))
        .withColumn("log_amount", F.log1p("amount"))
        .withColumn("dest_is_merchant", F.col("nameDest").startswith("M").cast("double"))
        .withColumn("amount_to_orig_balance", F.col("amount") / (F.col("oldbalanceOrg") + 1.0))
        .withColumn("orig_emptied", ((F.col("oldbalanceOrg") > 0) & (F.col("newbalanceOrig") == 0)).cast("double"))
        .withColumn("dest_balances_zero",
                    ((F.col("oldbalanceDest") == 0) & (F.col("newbalanceDest") == 0)).cast("double"))
        .withColumn("error_balance_orig", F.col("newbalanceOrig") + F.col("amount") - F.col("oldbalanceOrg"))
        .withColumn("error_balance_dest", F.col("oldbalanceDest") + F.col("amount") - F.col("newbalanceDest"))
    )


def add_history_features(df):
    """Per-account history from EARLIER transactions only (window ends one row before the current one).
    Needs a shuffle by account over millions of rows: the expensive, 'big data' part of feature engineering.
    Computed per source, because real and synthetic accounts are different worlds."""
    order = ["step", "txn_id"]
    past = Window.unboundedPreceding, -1
    w_dest = Window.partitionBy("source", "nameDest").orderBy(*order).rowsBetween(*past)
    w_orig = Window.partitionBy("source", "nameOrig").orderBy(*order).rowsBetween(*past)
    return (
        df.withColumn("dest_prior_count", F.count(F.lit(1)).over(w_dest).cast("double"))
        .withColumn("dest_prior_amount", F.coalesce(F.sum("amount").over(w_dest), F.lit(0.0)))
        .withColumn("orig_prior_count", F.count(F.lit(1)).over(w_orig).cast("double"))
    )

print("feature functions loaded: add_row_features, add_history_features")
