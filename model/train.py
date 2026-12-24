

import gc
import json
import logging
import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
import mlflow

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

warnings.filterwarnings("ignore", category=FutureWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("fraud_training")

RANDOM_STATE = 42
SAMPLE_SIZE = 30_000
N_TRIALS = 3
SHAP_SAMPLE_SIZE = 100
TARGET_COL = "isFraud"


def load_memory_efficient_sample(data_path: str) -> pd.DataFrame:
    """Read CSV in chunks and create a stratified sample without loading the full dataset."""
    logger.info("Inspecting CSV columns and data types...")
    probe = pd.read_csv(data_path, nrows=10_000)

    if TARGET_COL not in probe.columns:
        raise ValueError(f"Target column '{TARGET_COL}' was not found in {data_path}")

    dtype_map = {}
    for column in probe.columns:
        if column == TARGET_COL:
            dtype_map[column] = "int8"
        elif pd.api.types.is_numeric_dtype(probe[column]):
            dtype_map[column] = "float32"
        elif pd.api.types.is_object_dtype(probe[column]):
            dtype_map[column] = "string"

    del probe
    gc.collect()

    logger.info("Reading CSV in chunks of 50,000 rows...")
    sampled_chunks = []

    for chunk_number, chunk in enumerate(
        pd.read_csv(data_path, dtype=dtype_map, chunksize=50_000),
        start=1,
    ):
        if TARGET_COL not in chunk.columns:
            raise ValueError(f"Target column '{TARGET_COL}' was not found")

        chunk.drop(
            columns=[c for c in ["TransactionID", "TransactionDT"] if c in chunk.columns],
            inplace=True,
        )

        # Sample both classes separately to preserve class representation.
        chunk_sample = chunk.groupby(
            TARGET_COL, group_keys=False, observed=True
        ).sample(frac=0.06, random_state=RANDOM_STATE)

        sampled_chunks.append(chunk_sample)
        logger.info("Processed chunk %s; selected %s rows.", chunk_number, len(chunk_sample))

        del chunk, chunk_sample
        gc.collect()

    candidates = pd.concat(sampled_chunks, ignore_index=True)
    del sampled_chunks
    gc.collect()

    if len(candidates) > SAMPLE_SIZE:
        sample, unused_rows = train_test_split(
            candidates,
            train_size=SAMPLE_SIZE,
            stratify=candidates[TARGET_COL],
            random_state=RANDOM_STATE,
        )
        del unused_rows, candidates
    else:
        sample = candidates

    sample = sample.reset_index(drop=True)
    gc.collect()

    logger.info(
        "Sample ready: %s rows; fraud rate %.4f%%",
        len(sample),
        sample[TARGET_COL].mean() * 100,
    )
    return sample
def split_data(df: pd.DataFrame):
    """Create stratified train, validation, and test partitions."""
    y = df[TARGET_COL].astype("int8")
    X = df.drop(columns=[TARGET_COL])

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )

    del X, y, X_temp, y_temp, df
    gc.collect()

    return (
        X_train.copy(),
        X_val.copy(),
        X_test.copy(),
        y_train.copy(),
        y_val.copy(),
        y_test.copy(),
    )


def fit_preprocessing(X_train, X_val, X_test):
    """
    Fit medians and LabelEncoders on training data only.
    Unknown validation/test categories are encoded as -1.
    """
    numeric_columns = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X_train.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    preprocessing_info = {
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "median_values": {},
    }

    encoders = {}

    # Numeric preprocessing: learn medians from training data only.
    for column in numeric_columns:
        median_value = X_train[column].median()
        if pd.isna(median_value):
            median_value = 0.0
        median_value = float(median_value)
        preprocessing_info["median_values"][column] = median_value

        for frame in (X_train, X_val, X_test):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame[column] = frame[column].fillna(median_value).astype("float32")

    # Categorical preprocessing: fit encoders on training data only.
    for column in categorical_columns:
        train_values = X_train[column].astype("string").fillna("missing").astype(str)
        val_values = X_val[column].astype("string").fillna("missing").astype(str)
        test_values = X_test[column].astype("string").fillna("missing").astype(str)

        encoder = LabelEncoder()
        encoder.fit(train_values)
        encoders[column] = encoder

        mapping = {value: index for index, value in enumerate(encoder.classes_)}

        X_train[column] = train_values.map(mapping).astype("int32")
        X_val[column] = val_values.map(mapping).fillna(-1).astype("int32")
        X_test[column] = test_values.map(mapping).fillna(-1).astype("int32")

    # The order is saved and reused by the prediction API.
    feature_columns = X_train.columns.tolist()

    X_train = X_train[feature_columns].astype("float32")
    X_val = X_val[feature_columns].astype("float32")
    X_test = X_test[feature_columns].astype("float32")

    return (
        X_train,
        X_val,
        X_test,
        feature_columns,
        encoders,
        preprocessing_info,
    )


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "train_transaction.csv")

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Place train_transaction.csv inside the model folder."
        )

    logger.info("XGBoost version: %s", xgb.__version__)
    logger.info("Optuna version: %s", optuna.__version__)
    logger.info("Loading dataset: %s", data_path)

    df = load_memory_efficient_sample(data_path)

    logger.info("Splitting data into train / validation / test...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    logger.info(
        "Rows - train: %s, validation: %s, test: %s",
        len(X_train),
        len(X_val),
        len(X_test),
    )

    logger.info("Fitting preprocessing on training data only...")
    (
        X_train,
        X_val,
        X_test,
        feature_columns,
        label_encoders,
        preprocessing_info,
    ) = fit_preprocessing(X_train, X_val, X_test)

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    imbalance_ratio = negative_count / max(positive_count, 1)

    logger.info(
        "Training class counts - legitimate: %s, fraud: %s, ratio: %.2f",
        negative_count,
        positive_count,
        imbalance_ratio,
    )

    logger.info("Starting Optuna tuning (%s trials) on validation PR-AUC...", N_TRIALS)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 250, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.9),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "scale_pos_weight": imbalance_ratio
            * trial.suggest_float("positive_weight_multiplier", 0.7, 1.3),
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "max_bin": 128,
            "n_jobs": 2,
            "random_state": RANDOM_STATE,
            "early_stopping_rounds": 25,
        }

        candidate = xgb.XGBClassifier(**params)
        candidate.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        val_probabilities = candidate.predict_proba(X_val)[:, 1]
        score = average_precision_score(y_val, val_probabilities)

        del candidate
        gc.collect()
        return score

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS)

    best_params = study.best_params.copy()
    logger.info("Best validation PR-AUC: %.6f", study.best_value)
    logger.info("Best Optuna parameters: %s", best_params)

    # Convert the sampled multiplier into XGBoost's actual class weight.
    best_params["scale_pos_weight"] = (
        imbalance_ratio * best_params.pop("positive_weight_multiplier")
    )

    final_params = {
        **best_params,
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "max_bin": 128,
        "n_jobs": 2,
        "random_state": RANDOM_STATE,
    }

    # Refit using train + validation after tuning is complete.
    logger.info("Training final model on train + validation data...")
    X_train_full = pd.concat([X_train, X_val], axis=0, ignore_index=True)
    y_train_full = pd.concat([y_train, y_val], axis=0, ignore_index=True)

    final_model = xgb.XGBClassifier(**final_params)
    final_model.fit(X_train_full, y_train_full, verbose=False)

    del X_train_full, y_train_full
    gc.collect()

    # The test set is used only here, after model selection is complete.
    logger.info("Evaluating once on the untouched test split...")
    test_probabilities = final_model.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= 0.5).astype("int8")

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, test_probabilities)),
        "pr_auc": float(average_precision_score(y_test, test_probabilities)),
        "f1_score": float(f1_score(y_test, test_predictions, zero_division=0)),
        "precision": float(
            precision_score(y_test, test_predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_test, test_predictions, zero_division=0)),
        "threshold": 0.5,
        "sample_size": int(len(X_train) + len(X_val) + len(X_test)),
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
    }

    logger.info("Final test metrics:")
    for name, value in metrics.items():
        logger.info("  %s: %s", name, value)

    # Confusion matrix.
    cm = confusion_matrix(y_test, test_predictions)
    fig, ax = plt.subplots(figsize=(7, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Legitimate", "Fraud"],
    ).plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title("Fraud Detection - Test Confusion Matrix")
    fig.tight_layout()
    cm_path = os.path.join(base_dir, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=140)
    plt.close(fig)

    # SHAP explanations on a small test sample to control memory use.
    logger.info("Calculating SHAP values on up to %s test rows...", SHAP_SAMPLE_SIZE)
    shap_sample = X_test.sample(
        n=min(SHAP_SAMPLE_SIZE, len(X_test)),
        random_state=RANDOM_STATE,
    )
    explainer = shap.TreeExplainer(final_model)
    shap_raw = explainer.shap_values(shap_sample)

    if isinstance(shap_raw, list):
        shap_values = np.asarray(shap_raw[-1])
    else:
        shap_values = np.asarray(shap_raw)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, -1]

    shap.summary_plot(shap_values, shap_sample, show=False, max_display=15)
    shap_path = os.path.join(base_dir, "shap_summary.png")
    plt.savefig(shap_path, bbox_inches="tight", dpi=140)
    plt.close("all")

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance = (
        pd.DataFrame(
            {"feature": feature_columns, "importance": mean_abs_shap}
        )
        .sort_values("importance", ascending=False)
        .head(10)
    )
    importance_path = os.path.join(base_dir, "feature_importance.json")
    with open(importance_path, "w", encoding="utf-8") as file:
        json.dump(
            dict(zip(importance["feature"], importance["importance"].astype(float))),
            file,
            indent=4,
        )

    # Save the artifacts expected by app/main.py.
    model_path = os.path.join(base_dir, "fraud_model.pkl")
    joblib.dump(final_model, model_path, compress=3)

    with open(
        os.path.join(base_dir, "feature_columns.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(feature_columns, file, indent=2)

    joblib.dump(
        label_encoders,
        os.path.join(base_dir, "label_encoders.pkl"),
        compress=3,
    )

    with open(
        os.path.join(base_dir, "preprocessing_info.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(preprocessing_info, file, indent=2)

    with open(
        os.path.join(base_dir, "model_metrics.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=2)

    # MLflow tracking is local to this project.
    mlflow.set_experiment("fraud-detection")
    with mlflow.start_run():
        mlflow.log_params(final_params)
        mlflow.log_metrics(
            {
                "test_roc_auc": metrics["roc_auc"],
                "test_pr_auc": metrics["pr_auc"],
                "test_f1": metrics["f1_score"],
                "test_precision": metrics["precision"],
                "test_recall": metrics["recall"],
            }
        )
        mlflow.log_artifact(cm_path)
        mlflow.log_artifact(shap_path)
        mlflow.log_artifact(importance_path)
        mlflow.log_artifact(os.path.join(base_dir, "model_metrics.json"))

    logger.info("Training pipeline completed.")
    logger.info("Saved model: %s", model_path)
    logger.info("Saved preprocessing and feature artifacts in: %s", base_dir)
    logger.info(
        "Reminder: this is a 30,000-row baseline sample, not a full-dataset result."
    )


if __name__ == "__main__":
    main()



