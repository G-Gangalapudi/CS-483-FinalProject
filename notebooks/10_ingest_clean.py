# Databricks notebook source
# MAGIC %md
# MAGIC # 10 · Ingest and clean
# MAGIC **Owner: Ritesh (ranne3)** · Reads `transactions_raw` → writes `transactions_clean` and `data_quality_checks`
# MAGIC
# MAGIC 1. Load all four sources (CSV + JSON, real + synthetic) into one table, or reuse `transactions_raw`.
# MAGIC 2. Validate: missing values, duplicates, invalid types/labels, negative amounts, step ranges.
# MAGIC 3. Add a permanent `txn_id` and **flag** (not "fix") known quality problems so later notebooks can
# MAGIC    measure their effect.
# MAGIC 4. Write the clean table, partitioned by `source` and `month`, plus a table of every check.

# COMMAND ----------

# MAGIC %run ./01_config

# COMMAND ----------

# MAGIC %md ## 1. Load

# COMMAND ----------

with timed("load"):
    if table_exists(RAW_TABLE):
        raw = read_table(RAW_TABLE)
        print(f"using existing table {T(RAW_TABLE)}")
    else:  # build it from the four files in the volume
        parts = []
        for fname, fmt, source, month in RAW_FILES:
            reader = spark.read.schema(RAW_SCHEMA_DDL).option("mode", "FAILFAST")
            path = f"{VOLUME_PATH}/{fname}"
            df = reader.option("header", True).csv(path) if fmt == "csv" else reader.option("multiLine", True).json(path)
            parts.append(df.withColumn("source", F.lit(source)).withColumn("month", F.lit(month))
                           .withColumn("source_file", F.lit(fname)))
        raw = parts[0]
        for p in parts[1:]:
            raw = raw.unionByName(p)
        write_table(raw, RAW_TABLE, partition_by=["source", "month"])
        raw = read_table(RAW_TABLE)
    raw_rows = raw.count()
print(f"raw rows: {raw_rows:,}")

# COMMAND ----------

# MAGIC %md ## 2. Validate the raw data

# COMMAND ----------

checks = []  # (source, check, value, rows_checked, ok, note)

def add_check(source, name, value, rows, ok, note=""):
    checks.append((source, name, float(value), int(rows), bool(ok), note))

with timed("validate"):
    per_source = raw.groupBy("source", "month").agg(
        F.count("*").alias("rows"),
        *[F.sum(F.col(c).isNull().cast("int")).alias(f"null_{c}") for c in RAW_COLUMNS],
        F.sum((~F.col("type").isin(TYPES)).cast("int")).alias("bad_type"),
        F.sum((~F.col(LABEL).isin(0, 1)).cast("int")).alias("bad_label"),
        F.sum((F.col("amount") < 0).cast("int")).alias("negative_amount"),
        F.sum(((F.col("oldbalanceOrg") < 0) | (F.col("newbalanceOrig") < 0) |
               (F.col("oldbalanceDest") < 0) | (F.col("newbalanceDest") < 0)).cast("int")).alias("negative_balance"),
        F.sum(((F.col("isFlaggedFraud") == 1) & (F.col(LABEL) == 0)).cast("int")).alias("flagged_not_fraud"),
        F.sum(F.col(LABEL)).alias("frauds"),
        F.min("step").alias("min_step"), F.max("step").alias("max_step"),
    ).collect()
    for r in per_source:
        src = f"{r['source']}/m{r['month']}"
        nulls = sum(r[f"null_{c}"] for c in RAW_COLUMNS)
        add_check(src, "missing values", nulls, r["rows"], nulls == 0)
        add_check(src, "unknown transaction type", r["bad_type"], r["rows"], r["bad_type"] == 0)
        add_check(src, "label not 0/1", r["bad_label"], r["rows"], r["bad_label"] == 0)
        add_check(src, "negative amount", r["negative_amount"], r["rows"], r["negative_amount"] == 0)
        add_check(src, "negative balance", r["negative_balance"], r["rows"], r["negative_balance"] == 0)
        add_check(src, "isFlaggedFraud=1 but not fraud", r["flagged_not_fraud"], r["rows"], r["flagged_not_fraud"] == 0)
        add_check(src, "fraud rate %", 100 * r["frauds"] / r["rows"], r["rows"], 0 < r["frauds"] < r["rows"],
                  "extreme imbalance is expected (~0.13%)")
        add_check(src, "step range", r["max_step"] - r["min_step"] + 1, r["rows"], True,
                  f"steps {r['min_step']}-{r['max_step']}")

    # Exact duplicates across all original columns (+ source): a full shuffle over every row
    distinct_rows = raw.select(*RAW_COLUMNS, "source").distinct().count()
    add_check("all", "exact duplicate rows", raw_rows - distinct_rows, raw_rows, raw_rows == distinct_rows)

# COMMAND ----------

# MAGIC %md ## 3. Clean, add ids and quality flags

# COMMAND ----------

with timed("clean"):
    clean = (
        raw.dropDuplicates([*RAW_COLUMNS, "source"])
        .withColumn("txn_id", F.monotonically_increasing_id())   # fixed once written; used to join later tables
        .withColumn("day", ((F.col("step") - 1) / 24).cast("int") + 1)
        .withColumn("is_merchant_dest", F.col("nameDest").startswith("M"))
        # Quality FLAGS: documented PaySim quirks; we keep the rows and measure the effect later
        .withColumn("flag_zero_amount", F.col("amount") == 0)
        .withColumn("flag_overdraft", (F.col("type") != "CASH_IN") & (F.col("amount") > F.col("oldbalanceOrg") + 0.01))
        .withColumn("flag_orig_balance_mismatch",
                    F.when(F.col("type") == "CASH_IN",
                           F.abs(F.col("oldbalanceOrg") + F.col("amount") - F.col("newbalanceOrig")) > 0.01)
                    .otherwise(F.abs(F.col("oldbalanceOrg") - F.col("amount") - F.col("newbalanceOrig")) > 0.01))
        .withColumn("flag_dest_info_missing", F.col("is_merchant_dest"))
        .withColumn("flag_dest_balances_zero",
                    (~F.col("is_merchant_dest")) & (F.col("oldbalanceDest") == 0) &
                    (F.col("newbalanceDest") == 0) & (F.col("amount") > 0))
    )
    if "source_file" in clean.columns:
        clean = clean.drop("source_file")
    write_table(clean, CLEAN_TABLE, partition_by=["source", "month"])
    clean = read_table(CLEAN_TABLE)
    clean_rows = clean.count()
print(f"clean rows: {clean_rows:,}")

# COMMAND ----------

# MAGIC %md ## 4. Flag rates per source (how dirty is each source?)

# COMMAND ----------

FLAGS = ["flag_zero_amount", "flag_overdraft", "flag_orig_balance_mismatch",
         "flag_dest_info_missing", "flag_dest_balances_zero"]
with timed("flag_rates"):
    rates = clean.groupBy("source", "month").agg(
        F.count("*").alias("rows"), *[F.sum(F.col(f).cast("int")).alias(f) for f in FLAGS]
    ).collect()
    for r in rates:
        src = f"{r['source']}/m{r['month']}"
        for f in FLAGS:
            add_check(src, f, 100 * r[f] / r["rows"], r["rows"], True, "% of rows (flag only, rows kept)")
    ids_unique = clean.select("txn_id").distinct().count() == clean_rows
    add_check("all", "txn_id unique", 0 if ids_unique else 1, clean_rows, ids_unique)
    add_check("all", "rows kept after cleaning", clean_rows, raw_rows, clean_rows == distinct_rows)

quality = spark.createDataFrame(checks, "source STRING, check STRING, value DOUBLE, rows_checked BIGINT, "
                                        "ok BOOLEAN, note STRING")
write_table(quality, QUALITY_TABLE)
display(read_table(QUALITY_TABLE).orderBy("source", "check"))

# COMMAND ----------

failed = [c for c in checks if not c[4]]
print(f"{len(checks) - len(failed)}/{len(checks)} checks OK · {clean_rows:,} clean rows in {T(CLEAN_TABLE)}")
for c in failed:
    print("NOT OK:", c)
log_run("10_ingest_clean", clean_rows, {"checks": len(checks), "failed": len(failed)})
