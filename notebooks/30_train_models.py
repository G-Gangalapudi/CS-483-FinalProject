# Databricks notebook source
# MAGIC %md
# MAGIC # 30 · Train models
# MAGIC **Owner: Joel (jjohn345)** · Reads `model_input` → writes `predictions`, `model_runs`, `feature_importance`
# MAGIC and saves each model to the volume (`models/<run_id>`)
# MAGIC
# MAGIC For every run in `RUNS` (01_config): fit Logistic Regression or Random Forest with class weights on the
# MAGIC experiment's training rows, then score its validation and test rows. Evaluation happens in `40_evaluate`.
# MAGIC
# MAGIC **Compute tip (Free Edition daily quota):** set the `runs` parameter to a comma-separated subset of
# MAGIC run ids (e.g. `A__logistic_regression__full`) to train a few at a time. Default `all` trains all nine.

# COMMAND ----------

# MAGIC %run ./01_config

# COMMAND ----------

# MAGIC %run ./03_model_functions

# COMMAND ----------

if ON_DATABRICKS:
    dbutils.widgets.text("runs", "all")
    dbutils.widgets.text("neg_fraction", "1.0")
    RUN_FILTER = dbutils.widgets.get("runs")
    NEG_FRACTION = float(dbutils.widgets.get("neg_fraction"))
else:
    RUN_FILTER = os.environ.get("CS483_RUNS", "all")
    NEG_FRACTION = float(os.environ.get("CS483_NEG_FRACTION", "1.0"))
# NEG_FRACTION < 1 keeps that share of legitimate TRAINING rows only (faster); weights rebalance the classes.

selected = [r for r in RUNS if RUN_FILTER == "all" or run_id(*r) in [x.strip() for x in RUN_FILTER.split(",")]]
print(f"{len(selected)} run(s):", [run_id(*r) for r in selected])

model_input = read_table(MODEL_INPUT_TABLE)
keep_cols = ["txn_id", "source", "month", "step", "type", "amount", LABEL]

# COMMAND ----------

# MAGIC %md ## Train and score each run

# COMMAND ----------

MODEL_RUNS_SCHEMA = ("run_id STRING, experiment STRING, model STRING, feature_set STRING, n_features INT, "
                     "train_rows BIGINT, train_frauds BIGINT, neg_fraction DOUBLE, params STRING, "
                     "train_seconds DOUBLE, score_seconds DOUBLE, model_path STRING, save_error STRING, "
                     "trained_by STRING, trained_at TIMESTAMP")
RUN_COLS = [c.split()[0] for c in MODEL_RUNS_SCHEMA.split(", ")]
prev_runs = [r.asDict() for r in read_table(MODEL_RUNS_TABLE).collect()] if table_exists(MODEL_RUNS_TABLE) else []
run_rows = [r for r in prev_runs if r["run_id"] not in {run_id(*s) for s in selected}]
importance_rows = []

for i, (experiment, model_name, feature_set) in enumerate(selected):
    rid = run_id(experiment, model_name, feature_set)
    col = split_col(experiment)
    cols = FEATURE_SETS[feature_set]
    print(f"\n=== {rid} ({i + 1}/{len(selected)}) ===")

    train = model_input.filter(F.col(col) == "train")
    if NEG_FRACTION < 1.0:
        train = train.sampleBy(LABEL, {0: NEG_FRACTION, 1: 1.0}, seed=SEED)
    weights = class_weights(train)
    train = add_weights(train, weights)

    t0 = time.perf_counter()
    model = build_pipeline(model_name, cols, LR_PARAMS, RF_PARAMS, seed=SEED).fit(train)
    train_seconds = round(time.perf_counter() - t0, 2)
    print(f"trained in {train_seconds}s · weights {weights}")

    # Score validation + test rows; keep only what evaluation and error analysis need
    t0 = time.perf_counter()
    scored = (score(model, model_input.filter(F.col(col).isin("val", "test")))
              .select(*keep_cols, F.col(col).alias("split"), "p_fraud")
              .withColumn("run_id", F.lit(rid)).withColumn("experiment", F.lit(experiment))
              .withColumn("model", F.lit(model_name)).withColumn("feature_set", F.lit(feature_set)))
    if table_exists(PREDICTIONS_TABLE):   # replace this run's old predictions, keep other runs
        others = read_table(PREDICTIONS_TABLE).filter(F.col("run_id") != rid)
        write_table(others, "tmp_predictions_keep")
        write_table(read_table("tmp_predictions_keep").unionByName(scored), PREDICTIONS_TABLE,
                    partition_by=["run_id"])
        drop_table("tmp_predictions_keep")
    else:
        write_table(scored, PREDICTIONS_TABLE, partition_by=["run_id"])
    score_seconds = round(time.perf_counter() - t0, 2)

    kind, values = feature_weights(model)
    for name, v in zip(feature_names(model, cols), values):
        importance_rows.append((rid, name, kind, v))

    save_path, save_error = f"{VOLUME_PATH}/models/{rid}", None
    try:
        model.write().overwrite().save(save_path)
    except Exception as exc:  # noqa: BLE001 - saving is optional; 41_streaming can retrain if needed
        save_path, save_error = None, f"{type(exc).__name__}: {str(exc)[:200]}"
        print("model not saved:", save_error)

    counts = {r[LABEL]: r["count"] for r in train.groupBy(LABEL).count().collect()}
    run_rows.append({
        "run_id": rid, "experiment": experiment, "model": model_name, "feature_set": feature_set,
        "n_features": len(cols) + len(TYPES) - 1, "train_rows": int(sum(counts.values())),
        "train_frauds": int(counts.get(1, 0)), "neg_fraction": NEG_FRACTION,
        "params": json.dumps(LR_PARAMS if model_name == "logistic_regression" else RF_PARAMS),
        "train_seconds": train_seconds, "score_seconds": score_seconds,
        "model_path": save_path, "save_error": save_error,
        "trained_by": current_user(), "trained_at": datetime.now(timezone.utc).replace(tzinfo=None),
    })
    write_table(spark.createDataFrame([tuple(r[c] for c in RUN_COLS) for r in run_rows], MODEL_RUNS_SCHEMA),
                MODEL_RUNS_TABLE)

# COMMAND ----------

# MAGIC %md ## Results of this notebook

# COMMAND ----------

if importance_rows:
    imp = spark.createDataFrame(importance_rows, "run_id STRING, feature STRING, kind STRING, value DOUBLE")
    if table_exists(IMPORTANCE_TABLE):
        imp = read_table(IMPORTANCE_TABLE).filter(~F.col("run_id").isin([r[0] for r in importance_rows])).unionByName(imp)
        write_table(imp, "tmp_importance")
        imp = read_table("tmp_importance")
    write_table(imp, IMPORTANCE_TABLE)
    drop_table("tmp_importance")

display(read_table(MODEL_RUNS_TABLE).select("run_id", "train_rows", "train_frauds", "train_seconds",
                                            "score_seconds", "model_path").orderBy("run_id"))
display(read_table(IMPORTANCE_TABLE).withColumn("abs", F.abs("value"))
        .orderBy("run_id", F.desc("abs")).drop("abs"))
log_run("30_train_models", None, {"runs": [run_id(*r) for r in selected], "neg_fraction": NEG_FRACTION})
