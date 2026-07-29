"""Machine-learning pipeline for the real Startup Success Prediction dataset."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "startup_data_cleaned.csv"
MODEL_PATH = ROOT / "notebooks" / "models" / "startup_success_model.joblib"
METRICS_PATH = ROOT / "notebooks" / "models" / "metrics.json"

# We intentionally exclude startup name/city and outcome-leaking columns.
# These inputs are available before knowing the acquired/closed outcome.
FEATURES = [
    "funding_total_usd",
    "funding_rounds",
    "age_first_funding_year",
    "age_last_funding_year",
    "relationships",
    "milestones",
    "avg_participants",
    "category_code",
    "state_code",
    "has_VC",
    "has_angel",
    "has_roundA",
    "has_roundB",
    "has_roundC",
    "has_roundD",
    "is_top500",
    "funding_per_round",
    "funding_duration_years",
]
NUMERIC_FEATURES = [
    "funding_total_usd", "funding_rounds", "age_first_funding_year",
    "age_last_funding_year", "relationships", "milestones",
    "avg_participants", "has_VC", "has_angel", "has_roundA",
    "has_roundB", "has_roundC", "has_roundD", "is_top500",
    "funding_per_round", "funding_duration_years",
]
CATEGORICAL_FEATURES = ["category_code", "state_code"]
TARGET = "startup_status"


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAL_FEATURES),
    ])


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    data = pd.read_csv(DATA_PATH)
    missing = set(FEATURES + [TARGET]) - set(data.columns)
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(sorted(missing)))
    return data


def train_and_save_model() -> dict:
    """Train the four algorithms required by the project and save the best by F1."""
    data = load_dataset()
    X = data[FEATURES].copy()
    y = data[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=7, min_samples_leaf=4, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=350, min_samples_leaf=3, class_weight="balanced",
            random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=42, n_jobs=-1
        ),
    }

    scores, fitted = {}, {}
    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", _preprocessor()),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        prob = pipeline.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, pred)
        scores[name] = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
            "confusion_matrix": cm.tolist(),
        }
        fitted[name] = pipeline

    best_name = max(scores, key=lambda n: scores[n]["f1"])
    best_model = fitted[best_name]

    importance_result = permutation_importance(
        best_model, X_test, y_test, scoring="f1",
        n_repeats=8, random_state=42, n_jobs=-1
    )
    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": importance_result.importances_mean,
    }).sort_values("importance", ascending=False)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": best_model,
        "model_name": best_name,
        "features": FEATURES,
        "permutation_importance": importance.to_dict(orient="records"),
    }, MODEL_PATH)

    report = {
        "best_model": best_name,
        "metrics": scores,
        "dataset_rows": int(len(data)),
        "dataset_columns": int(data.shape[1]),
        "target_rate": round(float(y.mean()), 4),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def ensure_model() -> dict:
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        train_and_save_model()
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        train_and_save_model()
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def dataset_options() -> dict:
    data = load_dataset()
    return {
        "categories": sorted(data["category_code"].dropna().astype(str).unique().tolist()),
        "states": sorted(data["state_code"].dropna().astype(str).unique().tolist()),
    }


def predict_startup(values: dict) -> tuple[int, float]:
    artifact = ensure_model()
    row = pd.DataFrame([{feature: values[feature] for feature in FEATURES}])
    probability = float(artifact["model"].predict_proba(row)[0, 1])
    return int(probability >= 0.5), probability


def feature_importance() -> pd.DataFrame:
    artifact = ensure_model()
    return pd.DataFrame(artifact.get("permutation_importance", [])).head(12)


if __name__ == "__main__":
    report = train_and_save_model()
    print(f"Saved {report['best_model']} using {report['dataset_rows']} real startup records.")
