# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Shared configuration
# MAGIC **Owner: Gnana (ggang4)** · Loaded by every notebook with `%run ./01_config`
# MAGIC
# MAGIC One place for table names, column lists, experiment definitions, model settings and small helpers,
# MAGIC so all four of us read and write the same tables. Change a setting here, not inside other notebooks.
# MAGIC
# MAGIC Serverless rules followed everywhere: no `df.cache()`/`persist()`, no `spark.sparkContext`, no RDDs.
# MAGIC Intermediate results are written to tables instead of cached.

# COMMAND ----------

import json
import os
import shutil
import time
from contextlib import contextmanager
from datetime import datetime, timezone

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

# ---------------------------------------------------------------- environment
try:
    dbutils  # noqa: F821  (defined on Databricks)
    ON_DATABRICKS = True
except NameError:
    ON_DATABRICKS = False

if ON_DATABRICKS:
    dbutils.widgets.text("catalog", "workspace")
    dbutils.widgets.text("schema", "cs483_fraud")
    dbutils.widgets.text("volume", "raw_data")
    CATALOG = dbutils.widgets.get("catalog")
    SCHEMA = dbutils.widgets.get("schema")
    VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{dbutils.widgets.get('volume')}"
    TABLE_FORMAT = "delta"
else:  # local testing on a laptop with PySpark >= 4 (Spark Connect, same API as serverless)
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.remote(os.environ.get("CS483_SPARK_REMOTE", "local[*]")).getOrCreate()
    CATALOG = None
    SCHEMA = os.environ.get("CS483_SCHEMA", "cs483_fraud")
    VOLUME_PATH = os.environ["CS483_VOLUME_PATH"]
    TABLE_FORMAT = "parquet"

    def display(df, n=30):  # stand-in for Databricks display()
        (df if isinstance(df, DataFrame) else spark.createDataFrame(df)).show(n, truncate=False)

SEED = 42
LABEL = "isFraud"

# ---------------------------------------------------------------- table names
RAW_TABLE = "transactions_raw"              # built by 00_environment_check (all 4 files, untouched)
CLEAN_TABLE = "transactions_clean"          # 10_ingest_clean   (Ritesh)
QUALITY_TABLE = "data_quality_checks"       # 10_ingest_clean   (Ritesh)
EDA_PREFIX = "eda_"                         # 11_eda            (Ritesh)
FEATURES_TABLE = "features"                 # 20_features       (Pruthvi)
LEAKAGE_TABLE = "leakage_audit"             # 20_features       (Pruthvi)
MODEL_INPUT_TABLE = "model_input"           # 21_splits         (Pruthvi)
SPLIT_SUMMARY_TABLE = "split_summary"       # 21_splits         (Pruthvi)
PREDICTIONS_TABLE = "predictions"           # 30_train_models   (Joel)
MODEL_RUNS_TABLE = "model_runs"             # 30_train_models   (Joel)
IMPORTANCE_TABLE = "feature_importance"     # 30_train_models   (Joel)
SCALABILITY_TABLE = "scalability_results"   # 31_scalability    (Ritesh)
METRICS_TABLE = "metrics"                   # 40_evaluate       (Gnana)
CURVES_TABLE = "pr_curves"                  # 40_evaluate       (Gnana)
ERRORS_TABLE = "error_analysis"             # 40_evaluate       (Gnana)
STREAM_ARRIVALS_TABLE = "stream_arrivals"   # 41_streaming      (Pruthvi)
STREAM_SCORES_TABLE = "stream_scores"       # 41_streaming      (Pruthvi)
STREAM_ROUNDS_TABLE = "stream_rounds"       # 41_streaming      (Pruthvi)
PIPELINE_LOG_TABLE = "pipeline_log"         # every notebook appends one row per run

# ---------------------------------------------------------------- raw data
RAW_SCHEMA_DDL = ("step INT, type STRING, amount DOUBLE, nameOrig STRING, oldbalanceOrg DOUBLE, "
                  "newbalanceOrig DOUBLE, nameDest STRING, oldbalanceDest DOUBLE, newbalanceDest DOUBLE, "
                  "isFraud INT, isFlaggedFraud INT")
RAW_COLUMNS = [c.split()[0] for c in RAW_SCHEMA_DDL.split(", ")]
RAW_FILES = [  # file, format, source, month
    ("paysim_first_half.csv", "csv", "real", 1),
    ("paysim_second_half.json", "json", "real", 1),
    ("paysim_synthetic.csv", "csv", "synthetic", 1),
    ("paysim_synthetic_month2.json", "json", "synthetic", 2),
]
TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

# ---------------------------------------------------------------- features (defined in 02_feature_functions)
CATEGORICAL_FEATURES = ["type"]
BASE_FEATURES = ["amount", "log_amount", "hour_of_day", "day_of_week", "dest_is_merchant"]
BALANCE_FEATURES = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
                    "amount_to_orig_balance", "orig_emptied", "dest_balances_zero",
                    "error_balance_orig", "error_balance_dest"]
HISTORY_FEATURES = ["dest_prior_count", "dest_prior_amount", "orig_prior_count"]
FEATURE_SETS = {
    "full": BASE_FEATURES + BALANCE_FEATURES,                          # every row-level feature
    "no_balance": BASE_FEATURES,                                       # drops columns Kaggle warns about
    "full_history": BASE_FEATURES + BALANCE_FEATURES + HISTORY_FEATURES,  # + per-account history (windows)
}

# ---------------------------------------------------------------- experiments (split columns from 21_splits)
EXPERIMENTS = {
    "A_real_holdout": "Train/validate/test on the real PaySim data (random 70/15/15)",
    "B_real_to_synthetic": "Train/validate on real data, test on synthetic month 1 (different behaviour)",
    "C_month1_to_month2": "Train/validate on synthetic month 1, test on the following month (month 2)",
}
def split_col(experiment: str) -> str:
    return "split_" + experiment.split("_")[0]   # split_A, split_B, split_C

# ---------------------------------------------------------------- models (used by 30 and 31)
LR_PARAMS = {"maxIter": 50, "regParam": 0.001, "elasticNetParam": 0.0}
RF_PARAMS = {"numTrees": 50, "maxDepth": 8, "featureSubsetStrategy": "sqrt", "subsamplingRate": 0.8}
# Serverless limit: one Spark ML model <= 100 MB. 50 trees x depth 8 stays far below it.
RUNS = [  # (experiment, model, feature_set)
    ("A_real_holdout", "logistic_regression", "full"),
    ("A_real_holdout", "random_forest", "full"),
    ("A_real_holdout", "logistic_regression", "no_balance"),
    ("A_real_holdout", "random_forest", "no_balance"),
    ("A_real_holdout", "random_forest", "full_history"),
    ("B_real_to_synthetic", "logistic_regression", "full"),
    ("B_real_to_synthetic", "random_forest", "full"),
    ("C_month1_to_month2", "logistic_regression", "full"),
    ("C_month1_to_month2", "random_forest", "full"),
]
def run_id(experiment: str, model: str, feature_set: str) -> str:
    return f"{experiment.split('_')[0]}__{model}__{feature_set}"

TARGET_FPR = 0.001  # "keep false positives low": at most 100 false alarms per 100,000 legit transactions

# ---------------------------------------------------------------- helpers
def T(name: str) -> str:
    """Fully qualified table name."""
    return f"{CATALOG}.{SCHEMA}.{name}" if CATALOG else f"{SCHEMA}.{name}"

if ON_DATABRICKS:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
else:
    spark.sql(f"CREATE DATABASE IF NOT EXISTS {SCHEMA}")

def table_exists(name: str) -> bool:
    return spark.catalog.tableExists(T(name))

def read_table(name: str) -> DataFrame:
    return spark.table(T(name))

def write_table(df: DataFrame, name: str, mode: str = "overwrite", partition_by=None) -> None:
    w = df.write.format(TABLE_FORMAT).mode(mode)
    if TABLE_FORMAT == "delta":
        w = w.option("overwriteSchema", "true") if mode == "overwrite" else w.option("mergeSchema", "true")
    if partition_by:
        w = w.partitionBy(*partition_by)
    w.saveAsTable(T(name))

def drop_table(name: str) -> None:
    spark.sql(f"DROP TABLE IF EXISTS {T(name)}")

def remove_path(path: str) -> None:
    if ON_DATABRICKS:
        dbutils.fs.rm(path, True)
    else:
        shutil.rmtree(path, ignore_errors=True)

def stream_to_table(sdf: DataFrame, name: str, checkpoint: str):
    """Write a stream with an AvailableNow trigger (the trigger serverless supports): process every file
    that has arrived, then stop. Returns the query; call .awaitTermination()."""
    w = sdf.writeStream.option("checkpointLocation", checkpoint).trigger(availableNow=True)
    if TABLE_FORMAT == "delta":
        return w.format("delta").outputMode("append").toTable(T(name))
    return w.format("parquet").option("path", f"{VOLUME_PATH}/_local_tables/{name}").start()

def read_stream_table(name: str) -> DataFrame:
    if TABLE_FORMAT == "delta":
        return read_table(name)
    return spark.read.parquet(f"{VOLUME_PATH}/_local_tables/{name}")

def reset_stream_table(name: str) -> None:
    drop_table(name)
    if TABLE_FORMAT != "delta":
        remove_path(f"{VOLUME_PATH}/_local_tables/{name}")

def amount_bucket(col: str = "amount"):
    edges = [0, 1e3, 1e4, 5e4, 1e5, 2.5e5, 5e5, 1e6, 5e6]
    labels = ["<1K", "1K-10K", "10K-50K", "50K-100K", "100K-250K", "250K-500K", "500K-1M", "1M-5M", "5M+"]
    expr = F.when(F.col(col) >= edges[-1], labels[-1])
    for lo, hi, lab in zip(edges[:-1], edges[1:], labels[:-1]):
        expr = expr.when((F.col(col) >= lo) & (F.col(col) < hi), lab)
    return expr

AMOUNT_BUCKET_ORDER = ["<1K", "1K-10K", "10K-50K", "50K-100K", "100K-250K", "250K-500K", "500K-1M", "1M-5M", "5M+"]

def current_user() -> str:
    return spark.sql("SELECT current_user() AS u").first()["u"]

_TIMINGS = {}

@contextmanager
def timed(step: str):
    """Time a step and print it; results go to the pipeline log with log_run()."""
    t0 = time.perf_counter()
    print(f"[{step}] started")
    try:
        yield
    finally:
        _TIMINGS[step] = round(time.perf_counter() - t0, 2)
        print(f"[{step}] {_TIMINGS[step]}s")

def log_run(notebook: str, rows: int = None, details: dict = None) -> None:
    """Append one row per notebook run: who ran it, when, how long each step took."""
    row = [(notebook, current_user(), datetime.now(timezone.utc).replace(tzinfo=None),
            int(rows) if rows is not None else None, json.dumps(_TIMINGS), json.dumps(details or {}, default=str))]
    df = spark.createDataFrame(row, "notebook STRING, run_by STRING, run_at TIMESTAMP, rows BIGINT, "
                                    "step_seconds STRING, details STRING")
    write_table(df, PIPELINE_LOG_TABLE, mode="append")

print(f"config loaded · tables in {T('<name>')} · data in {VOLUME_PATH} · format {TABLE_FORMAT}")
