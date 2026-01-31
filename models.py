"""
Conversion prediction models.

Baseline: Logistic Regression
Advanced: XGBoost
"""
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
import xgboost as xgb

from config import MODELS_DIR
from features import get_model_features, get_feature_matrix

FEATURE_NAMES = [
    "touch_count",
    "channel_diversity",
    "journey_duration_days",
    "touches_paid_search",
    "touches_paid_social",
    "touches_email",
    "touches_organic_search",
    "touches_organic_social",
    "touches_direct",
    "touches_referral",
    "touches_display",
]


def train_baseline(
    X: pd.DataFrame | None = None,
    y: pd.Series | None = None,
    random_state: int = 42,
) -> tuple[LogisticRegression, dict]:
    """Train Logistic Regression baseline."""
    if X is None or y is None:
        X, y = get_model_features()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    model = LogisticRegression(max_iter=1000, random_state=random_state)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "auc": roc_auc_score(y_test, y_proba),
        "report": classification_report(y_test, y_pred, zero_division=0),
        "confusion": confusion_matrix(y_test, y_pred),
    }

    path = MODELS_DIR / "logistic_baseline.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"Baseline model saved: {path}")

    return model, metrics


def train_xgboost(
    X: pd.DataFrame | None = None,
    y: pd.Series | None = None,
    random_state: int = 42,
) -> tuple[xgb.XGBClassifier, dict]:
    """Train XGBoost model."""
    if X is None or y is None:
        X, y = get_model_features()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=random_state,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "auc": roc_auc_score(y_test, y_proba),
        "report": classification_report(y_test, y_pred, zero_division=0),
        "confusion": confusion_matrix(y_test, y_pred),
    }

    path = MODELS_DIR / "xgboost_model.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"XGBoost model saved: {path}")

    return model, metrics


def load_model(name: str = "xgboost"):
    """Load saved model."""
    path = MODELS_DIR / f"{name}_model.pkl" if name == "xgboost" else MODELS_DIR / "logistic_baseline.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)
