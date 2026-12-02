# Databricks notebook source
# MAGIC %md
# MAGIC # 41 · Streaming: month 2 arrives week by week (Velocity)
# MAGIC **Owner: Pruthvi (pbira2)** · Reads `transactions_clean`, `model_runs`, `metrics` → writes `stream_arrivals`,
# MAGIC `stream_scores`, `stream_rounds`
# MAGIC
# MAGIC Simulates new data landing in storage: each **round**, one more week of month-2 transactions is written
# MAGIC as JSON files into a landing folder. Spark **Structured Streaming** (AvailableNow trigger, the mode
# MAGIC serverless supports) picks up only the new files, computes row-level features and appends them to
# MAGIC `stream_arrivals`. The month-1 model then scores the new rows and raises alerts.
# MAGIC We record rows, seconds and rows/second per round.

# COMMAND ----------

# MAGIC %run ./01_config

# COMMAND ----------

# MAGIC %run ./02_feature_functions

# COMMAND ----------

# MAGIC %run ./03_model_functions

# COMMAND ----------

RUN = run_id("C_month1_to_month2", "random_forest", "full")   # model trained on month 1 only
FEATURES = FEATURE_SETS["full"]                               # row-level only: computable on a stream
DAYS_PER_ROUND = 7
STREAM_DIR = f"{VOLUME_PATH}/stream"
LANDING, CHECKPOINT = f"{STREAM_DIR}/landing", f"{STREAM_DIR}/checkpoint"
STREAM_SCHEMA = RAW_SCHEMA_DDL + ", txn_id BIGINT, day INT, arrival_round INT"

# Load the saved month-1 model; if it isn't available, retrain it here (same settings as 30_train_models)
model, model_source = None, None
if table_exists(MODEL_RUNS_TABLE):
    saved = read_table(MODEL_RUNS_TABLE).filter(F.col("run_id") == RUN).select("model_path").collect()
    if saved and saved[0]["model_path"]:
        try:
            model, model_source = PipelineModel.load(saved[0]["model_path"]), saved[0]["model_path"]
        except Exception as exc:  # noqa: BLE001
            print("could not load saved model:", str(exc)[:200])
if model is None:
    train = read_table(MODEL_INPUT_TABLE).filter(F.col("split_C") == "train")
    model = build_pipeline("random_forest", FEATURES, LR_PARAMS, RF_PARAMS, seed=SEED).fit(
        add_weights(train, class_weights(train)))
    model_source = "retrained in 41_streaming"
threshold = 0.5
if table_exists(METRICS_TABLE):
    t = read_table(METRICS_TABLE).filter((F.col("run_id") == RUN) & (F.col("threshold_strategy") == "max_f1")) \
        .select("threshold").collect()
    threshold = t[0]["threshold"] if t else threshold
print(f"model: {RUN} ({model_source}) · alert threshold {threshold}")

# COMMAND ----------

# MAGIC %md ## Reset, then replay month 2 round by round

# COMMAND ----------

remove_path(STREAM_DIR)
for name in (STREAM_ARRIVALS_TABLE, STREAM_SCORES_TABLE):
    reset_stream_table(name) if name == STREAM_ARRIVALS_TABLE else drop_table(name)

month2 = (read_table(CLEAN_TABLE).filter((F.col("source") == "synthetic") & (F.col("month") == 2))
          .select(*RAW_COLUMNS, "txn_id", "day"))
days = sorted(r["day"] for r in month2.select("day").distinct().collect())
rounds = [days[i:i + DAYS_PER_ROUND] for i in range(0, len(days), DAYS_PER_ROUND)]
print(f"{len(days)} days in {len(rounds)} rounds")

round_rows = []
for k, day_group in enumerate(rounds, start=1):
    # 1) new files land in storage
    t0 = time.perf_counter()
    month2.filter(F.col("day").isin(day_group)).withColumn("arrival_round", F.lit(k)) \
        .write.mode("append").json(LANDING)
    land_s = time.perf_counter() - t0

    # 2) the stream picks up only the files it has not seen yet, adds features, appends to stream_arrivals
    t0 = time.perf_counter()
    stream = (spark.readStream.schema(STREAM_SCHEMA).json(LANDING)
              .transform(add_row_features)
              .withColumn("ingested_at", F.current_timestamp()))
    stream_to_table(stream, STREAM_ARRIVALS_TABLE, CHECKPOINT).awaitTermination()
    ingest_s = time.perf_counter() - t0

    # 3) score this round's new rows with the month-1 model and raise alerts
    t0 = time.perf_counter()
    new_rows = read_stream_table(STREAM_ARRIVALS_TABLE).filter(F.col("arrival_round") == k)
    scored = (score(model, new_rows).withColumn("alert", F.col("p_fraud") >= threshold)
              .select("txn_id", "step", "day", "arrival_round", "type", "amount", LABEL, "p_fraud", "alert"))
    write_table(scored, STREAM_SCORES_TABLE, mode="append")
    score_s = time.perf_counter() - t0

    s = read_table(STREAM_SCORES_TABLE).filter(F.col("arrival_round") == k).agg(
        F.count("*").alias("rows"), F.sum(F.col("alert").cast("int")).alias("alerts"),
        F.sum(LABEL).alias("frauds"),
        F.sum((F.col("alert") & (F.col(LABEL) == 1)).cast("int")).alias("caught")).first()
    total_s = land_s + ingest_s + score_s
    round_rows.append((k, f"{day_group[0]}-{day_group[-1]}", int(s["rows"]), round(land_s, 2), round(ingest_s, 2),
                       round(score_s, 2), float(s["rows"] / total_s), int(s["alerts"] or 0), int(s["frauds"] or 0),
                       int(s["caught"] or 0), int((s["alerts"] or 0) - (s["caught"] or 0))))
    print(f"round {k}: days {day_group[0]}-{day_group[-1]} · {s['rows']:,} rows · ingest {ingest_s:.1f}s · "
          f"score {score_s:.1f}s · caught {s['caught']}/{s['frauds']} frauds · {s['alerts']} alerts")

# COMMAND ----------

rounds_df = spark.createDataFrame(round_rows, "round INT, days STRING, rows BIGINT, land_seconds DOUBLE, "
                                              "ingest_seconds DOUBLE, score_seconds DOUBLE, rows_per_second DOUBLE, "
                                              "alerts BIGINT, frauds BIGINT, caught BIGINT, false_alarms BIGINT")
write_table(rounds_df, STREAM_ROUNDS_TABLE)
display(read_table(STREAM_ROUNDS_TABLE).orderBy("round"))
total = read_table(STREAM_SCORES_TABLE).count()
print(f"streamed and scored {total:,} month-2 transactions in {len(rounds)} rounds")
log_run("41_streaming", total, {"run": RUN, "model_source": model_source, "threshold": threshold})
