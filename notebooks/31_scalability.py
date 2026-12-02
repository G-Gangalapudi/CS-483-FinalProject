# Databricks notebook source
# MAGIC %md
# MAGIC # 31 · Scalability: how does training time grow with data size?
# MAGIC **Owner: Ritesh (ranne3)** · Reads `model_input` → writes `scalability_results`
# MAGIC
# MAGIC Trains both models on growing fractions of experiment A's training data (10% → 100%) and records
# MAGIC training time, throughput (rows/second) and validation PR-AUC. Optional scale-up: train Logistic
# MAGIC Regression on **every** labelled row of all four sources (12.7M rows).
# MAGIC
# MAGIC Serverless compute does not let us choose the number of cores, so the core-count experiment
# MAGIC (1 → 2 → 4 cores) is run on a laptop with local Spark; see `docs/` for those results.

# COMMAND ----------

# MAGIC %run ./01_config

# COMMAND ----------

# MAGIC %run ./03_model_functions

# COMMAND ----------

from pyspark.ml.evaluation import BinaryClassificationEvaluator

if ON_DATABRICKS:
    dbutils.widgets.text("fractions", "0.1,0.25,0.5,1.0")
    dbutils.widgets.dropdown("scale_up_all_rows", "no", ["no", "yes"])
    FRACTIONS = [float(x) for x in dbutils.widgets.get("fractions").split(",")]
    SCALE_UP = dbutils.widgets.get("scale_up_all_rows") == "yes"
else:
    FRACTIONS = [float(x) for x in os.environ.get("CS483_FRACTIONS", "0.1,0.25,0.5,1.0").split(",")]
    SCALE_UP = os.environ.get("CS483_SCALE_UP", "no") == "yes"

FEATURE_SET = "full"
cols = FEATURE_SETS[FEATURE_SET]
model_input = read_table(MODEL_INPUT_TABLE)
train_all = model_input.filter(F.col("split_A") == "train")
val = model_input.filter(F.col("split_A") == "val")
evaluator = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="p_fraud", metricName="areaUnderPR")

plan = [(f, "A train", train_all) for f in FRACTIONS]
if SCALE_UP:
    plan.append((1.0, "all sources (12.7M)", model_input))

# COMMAND ----------

results = []
for fraction, data_name, data in plan:
    sub = data if fraction >= 1.0 else data.sampleBy(LABEL, {0: fraction, 1: fraction}, seed=SEED)
    write_table(sub, "tmp_scalability_sample")   # materialise so the timing measures training, not sampling
    sub = read_table("tmp_scalability_sample")
    rows = sub.count()
    weights = class_weights(sub)
    sub_w = add_weights(sub, weights)
    models = MODEL_NAMES if data_name == "A train" else ["logistic_regression"]
    for model_name in models:
        t0 = time.perf_counter()
        model = build_pipeline(model_name, cols, LR_PARAMS, RF_PARAMS, seed=SEED).fit(sub_w)
        seconds = round(time.perf_counter() - t0, 2)
        val_pr_auc = evaluator.evaluate(score(model, val)) if data_name == "A train" else None
        results.append((data_name, float(fraction), int(rows), model_name, seconds,
                        float(rows / seconds) if seconds else None, val_pr_auc))
        print(f"{data_name} {fraction:>5} · {rows:>10,} rows · {model_name:<19} · {seconds:>7}s · "
              f"val PR-AUC {val_pr_auc if val_pr_auc is None else round(val_pr_auc, 4)}")
drop_table("tmp_scalability_sample")

scal = spark.createDataFrame(results, "data STRING, fraction DOUBLE, rows BIGINT, model STRING, "
                                      "train_seconds DOUBLE, rows_per_second DOUBLE, val_pr_auc DOUBLE")
write_table(scal, SCALABILITY_TABLE)
display(read_table(SCALABILITY_TABLE).orderBy("model", "rows"))
log_run("31_scalability", None, {"fractions": FRACTIONS, "scale_up": SCALE_UP})
