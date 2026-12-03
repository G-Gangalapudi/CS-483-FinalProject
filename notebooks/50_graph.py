# Databricks notebook source
# MAGIC %md
# MAGIC # 50 · Result figures for ML.md and the presentation
# MAGIC Reads `metrics`, `pr_curves`, `feature_importance`, `scalability_results`, `stream_rounds`
# MAGIC → saves PNG files to the volume folder `figures/` (download them from Catalog → raw_data → figures).
# MAGIC
# MAGIC Run it **after** `40_evaluate`. Figures whose table does not exist yet (for example before
# MAGIC `31_scalability` or `41_streaming` has run) are skipped with a message, so it can be re-run at any time.
# MAGIC Only small summary tables reach the driver (≤ 1,000 curve points per run), never raw transactions.

# COMMAND ----------

# MAGIC %run ./01_config

# COMMAND ----------

import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

if not ON_DATABRICKS:
    matplotlib.use("Agg")

FIG_DIR = f"{VOLUME_PATH}/figures"
os.makedirs(FIG_DIR, exist_ok=True)

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {"logistic_regression": "#2a78d6", "random_forest": "#eb6834", "baseline": "#52514e"}
NICE = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest"}
EXP_NICE = {"A_real_holdout": "A · real holdout", "B_real_to_synthetic": "B · real → synthetic",
            "C_month1_to_month2": "C · month 1 → month 2"}
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 11, "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "legend.frameon": False,
    "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
})
saved = []


def save(fig, name, title, subtitle=None):
    h = fig.get_size_inches()[1]
    fig.subplots_adjust(top=1 - 1.3 / h)
    fig.text(0.01, 1 - 0.35 / h, title, fontsize=15, weight="bold", ha="left", va="center")
    if subtitle:
        fig.text(0.01, 1 - 0.65 / h, subtitle, fontsize=10.5, color=INK2, ha="left", va="center")
    path = f"{FIG_DIR}/{name}"
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
    saved.append(path)
    plt.show() if ON_DATABRICKS else plt.close(fig)
    print("saved", path)


def needs(*tables):
    missing = [t for t in tables if not table_exists(t)]
    if missing:
        print(f"skipped: table(s) {missing} not created yet")
    return not missing


metrics = read_table(METRICS_TABLE).toPandas() if table_exists(METRICS_TABLE) else None

# COMMAND ----------

# MAGIC %md ## 1 · Precision–recall curves (main metric: PR-AUC)

# COMMAND ----------

if needs(CURVES_TABLE, METRICS_TABLE):
    curves = read_table(CURVES_TABLE).filter(F.col("run_id").endswith("__full")).toPandas()
    exps = list(EXP_NICE)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, exp in zip(axes, exps):
        prefix = exp.split("_")[0]
        for model in ("logistic_regression", "random_forest"):
            rid = f"{prefix}__{model}__full"
            c = curves[curves.run_id == rid].sort_values("recall")
            if c.empty:
                continue
            auc = metrics[(metrics.run_id == rid)].pr_auc.iloc[0]
            ax.plot(c.recall, c.precision, color=COLOR[model], lw=2, label=f"{NICE[model]} (PR-AUC {auc:.3f})")
        base = metrics[(metrics.experiment == exp) & (metrics.model == "all_legit_baseline")]
        if not base.empty:
            ax.axhline(base.pr_auc.iloc[0], color=COLOR["baseline"], ls=":", lw=1.2,
                       label=f"Random guess ({base.pr_auc.iloc[0]:.4f})")
        ax.set_title(EXP_NICE[exp])
        ax.set_xlabel("Recall (share of fraud caught)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower left", fontsize=9)
    axes[0].set_ylabel("Precision (share of alerts that are fraud)")
    save(fig, "ml_01_pr_curves.png", "Precision–recall curves on the test set (full feature set)",
         "Higher and further right is better. The dotted line is the fraud rate: what random scoring achieves.")

# COMMAND ----------

# MAGIC %md ## 2 · PR-AUC for all 9 runs

# COMMAND ----------

if needs(METRICS_TABLE):
    m = metrics[(metrics.threshold_strategy == "max_f1")].copy()
    m["label"] = m.experiment.str[0] + " · " + m.feature_set
    order = [f"{e[0]} · {fs}" for e in EXP_NICE for fs in FEATURE_SETS if (m.label == f"{e[0]} · {fs}").any()]
    x = np.arange(len(order))
    w = 0.38
    fig, ax = plt.subplots(figsize=(12, 4.6))
    for i, model in enumerate(("logistic_regression", "random_forest")):
        vals = [m[(m.label == l) & (m.model == model)].pr_auc for l in order]
        vals = [v.iloc[0] if len(v) else np.nan for v in vals]
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), vals, w, color=COLOR[model], label=NICE[model])
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, order)
    ax.set_ylim(0, 1.25)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("PR-AUC on test")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2)
    save(fig, "ml_02_pr_auc_all_runs.png", "PR-AUC by experiment, feature set and model",
         "A = real holdout · B = real → synthetic · C = month 1 → month 2. Random guessing scores ≈ 0.0013.")

# COMMAND ----------

# MAGIC %md ## 3 · Fraud caught while keeping false alarms ≤ 0.1%

# COMMAND ----------

if needs(METRICS_TABLE):
    f = metrics[metrics.threshold_strategy.str.startswith("fpr_le")].copy()
    f = f.sort_values(["experiment", "model", "feature_set"])
    short = {"logistic_regression": "LR", "random_forest": "RF"}
    labels = [f"{r.experiment[0]} · {short[r.model]} · {r.feature_set}" for r in f.itertuples()]
    fig, ax = plt.subplots(figsize=(12, 0.5 * len(f) + 1.5))
    y = np.arange(len(f))[::-1]
    bars = ax.barh(y, 100 * f.recall, color=[COLOR[mo] for mo in f.model], height=0.6)
    for b, r in zip(bars, f.itertuples()):
        ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2,
                f"{100 * r.recall:.1f}% caught · {r.false_alarms_per_100k:.0f} false alarms per 100k",
                va="center", fontsize=9)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 130)
    ax.set_xlabel("Recall at the validation-chosen threshold (%)")
    ax.grid(axis="y", visible=False)
    save(fig, "ml_03_recall_at_low_fpr.png", "Answering the research question: fraud caught at FPR ≤ 0.1%",
         "Threshold chosen on validation so at most 100 of every 100,000 legit transactions are flagged; applied to test.")

# COMMAND ----------

# MAGIC %md ## 4 · Confusion matrices (best run per experiment, max-F1 threshold)

# COMMAND ----------

if needs(METRICS_TABLE):
    m = metrics[(metrics.threshold_strategy == "max_f1")]
    best = m.loc[m.groupby("experiment").pr_auc.idxmax()].sort_values("experiment")
    fig, axes = plt.subplots(1, len(best), figsize=(5.2 * len(best), 4.8))
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(wspace=0.08)
    for ax, r in zip(axes, best.itertuples()):
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=float)
        ax.imshow(np.log10(cm + 1), cmap="Blues", vmin=0, vmax=np.log10(cm.max() + 1) * 1.15)
        for (i, j), v in np.ndenumerate(cm):
            name = [["True negative", "False alarm"], ["Missed fraud", "Caught fraud"]][i][j]
            ax.text(j, i, f"{name}\n{int(v):,}", ha="center", va="center", fontsize=10,
                    color="white" if np.log10(v + 1) > 0.6 * np.log10(cm.max() + 1) else INK)
        ax.set_xticks([0, 1], ["Predicted legit", "Predicted fraud"])
        ax.set_yticks([0, 1], ["Actual legit", "Actual fraud"] if ax is axes[0] else ["", ""])
        ax.grid(False)
        ax.set_title(f"{EXP_NICE[r.experiment]}\n{NICE[r.model]} · {r.feature_set} · t = {r.threshold:.3f}", fontsize=11)
    save(fig, "ml_04_confusion_matrices.png", "Confusion matrices on the test set",
         "Shading is log-scaled because legit transactions outnumber fraud ~775 to 1.")

# COMMAND ----------

# MAGIC %md ## 5 · Most important features (experiment A, full feature set)

# COMMAND ----------

if needs(IMPORTANCE_TABLE):
    imp = read_table(IMPORTANCE_TABLE).filter(F.col("run_id").isin(
        "A__random_forest__full", "A__logistic_regression__full")).toPandas()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.subplots_adjust(wspace=0.55)
    for ax, model in zip(axes, ("random_forest", "logistic_regression")):
        d = imp[imp.run_id == f"A__{model}__full"].assign(abs=lambda t: t.value.abs())
        d = d.sort_values("abs", ascending=False).head(10)[::-1]
        ax.barh(d.feature, d["abs"], color=COLOR[model], height=0.6)
        ax.set_title(f"{NICE[model]} ({d.kind.iloc[0] if len(d) else ''})")
        ax.set_xlabel("Importance" if model == "random_forest" else "|Coefficient| (standardized features)")
        ax.grid(axis="y", visible=False)
    save(fig, "ml_05_feature_importance.png", "Top 10 features, experiment A",
         "Balance-based features (account emptied, balance errors) dominate; transaction type and amount follow.")

# COMMAND ----------

# MAGIC %md ## 6 · Scalability: training time as data grows

# COMMAND ----------

if needs(SCALABILITY_TABLE):
    s = read_table(SCALABILITY_TABLE).toPandas().sort_values("rows")
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for model in ("logistic_regression", "random_forest"):
        d = s[(s.model == model) & (s.data == "A train")]
        ax.plot(d.rows / 1e6, d.train_seconds, marker="o", ms=7, lw=2, color=COLOR[model], label=NICE[model])
        for r in d.itertuples():
            ax.annotate(f"{r.train_seconds:.0f}s", (r.rows / 1e6, r.train_seconds), textcoords="offset points",
                        xytext=(0, 9 if model == "random_forest" else -17), ha="center", fontsize=9)
    extra = s[s.data != "A train"]
    for r in extra.itertuples():
        ax.scatter(r.rows / 1e6, r.train_seconds, s=80, marker="D", color=COLOR[r.model], zorder=3)
        ax.annotate(f"{r.data}: {r.train_seconds:.0f}s", (r.rows / 1e6, r.train_seconds),
                    textcoords="offset points", xytext=(-10, 10), ha="right", fontsize=9)
    ax.set_xlabel("Training rows (millions)")
    ax.set_ylabel("Training time (seconds)")
    ax.set_ylim(0)
    ax.legend(loc="upper left")
    save(fig, "ml_06_scalability.png", "Training time grows roughly linearly with data size",
         "Spark distributes training across serverless workers; samples of experiment A's training split.")

# COMMAND ----------

# MAGIC %md ## 7 · Streaming: scoring month 2 as it arrives

# COMMAND ----------

if needs(STREAM_ROUNDS_TABLE):
    r = read_table(STREAM_ROUNDS_TABLE).toPandas().sort_values("round")
    x = np.arange(len(r))
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.bar(x - 0.2, r.frauds, 0.38, color="#2a78d6", label="Fraud in this round")
    ax.bar(x + 0.2, r.caught, 0.38, color="#eb6834", label="Caught by alerts")
    for i, row in enumerate(r.itertuples()):
        ax.text(i, max(row.frauds, row.caught) * 1.03, f"{row.false_alarms:,} false alarm{'' if row.false_alarms == 1 else 's'}\n{row.rows:,} rows",
                ha="center", fontsize=8.5, color=INK2)
    ax.set_xticks(x, [f"Round {row.round}\ndays {row.days}" for row in r.itertuples()])
    ax.set_ylabel("Transactions")
    ax.set_ylim(0, r.frauds.max() * 1.3)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    save(fig, "ml_07_streaming_rounds.png", "Velocity: month 2 streamed in weekly rounds and scored on arrival",
         "Structured Streaming (availableNow trigger) lands each round in Delta; the month-1 model scores it.")

# COMMAND ----------

print(f"{len(saved)} figure(s) in {FIG_DIR}:")
for p in saved:
    print(" ", p)
log_run("50_figures", None, {"figures": [os.path.basename(p) for p in saved]})