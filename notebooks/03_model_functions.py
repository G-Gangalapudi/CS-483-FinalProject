# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Model functions
# MAGIC **Owner: Joel (jjohn345)** · Loaded with `%run ./03_model_functions` by `30_train_models` (Joel),
# MAGIC `31_scalability` (Ritesh) and `41_streaming` (Pruthvi)
# MAGIC
# MAGIC Builds the Spark ML pipelines (encoding + assembling + scaling + classifier), computes class weights,
# MAGIC and turns model output into a plain `p_fraud` probability column.

# COMMAND ----------

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

MODEL_NAMES = ["logistic_regression", "random_forest"]


def class_weights(train_df, label="isFraud"):
    """Balanced weights w_c = N / (2 * n_c), from the TRAINING rows only.
    With ~0.13% fraud, each fraud row weighs several hundred times a legitimate one."""
    counts = {r[label]: r["count"] for r in train_df.groupBy(label).count().collect()}
    total = sum(counts.values())
    return {int(c): total / (2.0 * n) for c, n in counts.items()}


def add_weights(df, weights, label="isFraud"):
    return df.withColumn("w", F.when(F.col(label) == 1, F.lit(weights[1])).otherwise(F.lit(weights[0])))


def build_pipeline(model_name, feature_cols, lr_params, rf_params, seed=42, label="isFraud"):
    """Pipeline is fit on training rows only, so the encoder and scaler never see validation/test data."""
    indexer = StringIndexer(inputCol="type", outputCol="type_idx", stringOrderType="alphabetAsc",
                            handleInvalid="error")
    encoder = OneHotEncoder(inputCols=["type_idx"], outputCols=["type_ohe"], dropLast=True)
    if model_name == "logistic_regression":
        stages = [indexer, encoder,
                  VectorAssembler(inputCols=feature_cols + ["type_ohe"], outputCol="features_raw"),
                  StandardScaler(inputCol="features_raw", outputCol="features", withMean=False, withStd=True),
                  LogisticRegression(featuresCol="features", labelCol=label, weightCol="w", **lr_params)]
    elif model_name == "random_forest":   # trees don't need scaling
        stages = [indexer, encoder,
                  VectorAssembler(inputCols=feature_cols + ["type_ohe"], outputCol="features"),
                  RandomForestClassifier(featuresCol="features", labelCol=label, weightCol="w", seed=seed,
                                         **rf_params)]
    else:
        raise ValueError(f"unknown model {model_name}")
    return Pipeline(stages=stages)


def score(model, df):
    """Apply a fitted pipeline; P(fraud) becomes a normal double column `p_fraud`."""
    return model.transform(df).withColumn("p_fraud", vector_to_array("probability")[1])


def feature_names(model, feature_cols):
    """Readable names for each position in the feature vector (numeric columns, then one-hot types)."""
    labels = list(model.stages[0].labels)
    return feature_cols + [f"type={t}" for t in labels[:-1]]   # dropLast=True drops the last category


def feature_weights(model):
    """Random Forest importances, or Logistic Regression coefficients (on standardised features)."""
    clf = model.stages[-1]
    if hasattr(clf, "featureImportances"):
        return "importance", [float(x) for x in clf.featureImportances.toArray()]
    return "coefficient", [float(x) for x in clf.coefficients.toArray()]

print("model functions loaded: class_weights, add_weights, build_pipeline, score, feature_names, feature_weights")
