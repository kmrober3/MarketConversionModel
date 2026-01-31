"""
Multi-touch attribution models.

- Last-touch: 100% credit to final touchpoint before conversion
- First-touch: 100% credit to first touchpoint
- Model-based (SHAP or feature importance): credit proportional to feature impact
"""
import numpy as np
import pandas as pd

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

from features import get_journey_df, get_feature_matrix, get_model_features
from models import train_xgboost, FEATURE_NAMES

# Channel columns for attribution (exclude non-channel features)
CHANNEL_FEATURE_COLS = [
    "touches_paid_search",
    "touches_paid_social",
    "touches_email",
    "touches_organic_search",
    "touches_organic_social",
    "touches_direct",
    "touches_referral",
    "touches_display",
]


def last_touch_attribution() -> pd.DataFrame:
    """Last touchpoint receives 100% credit per conversion."""
    df = get_journey_df()
    df = df[df["converted"] == 1].copy()
    # Last touch per user
    last = df.sort_values("started_at").groupby("user_id").last().reset_index()
    last["credit"] = 1.0
    attr = last.groupby("channel_name")["credit"].sum().reset_index()
    attr["share"] = attr["credit"] / attr["credit"].sum()
    attr["model"] = "last_touch"
    return attr


def first_touch_attribution() -> pd.DataFrame:
    """First touchpoint receives 100% credit per conversion."""
    df = get_journey_df()
    df = df[df["converted"] == 1].copy()
    first = df.sort_values("started_at").groupby("user_id").first().reset_index()
    first["credit"] = 1.0
    attr = first.groupby("channel_name")["credit"].sum().reset_index()
    attr["share"] = attr["credit"] / attr["credit"].sum()
    attr["model"] = "first_touch"
    return attr


def shap_attribution(
    model=None,
    X: pd.DataFrame | None = None,
    background_samples: int = 500,
) -> pd.DataFrame:
    """
    Model-based attribution using mean |SHAP| per channel feature (or XGBoost
    feature importance if SHAP not installed). Channels with higher impact on
    conversion probability get more credit.
    """
    if X is None:
        X, y = get_model_features()
    if model is None:
        model, _ = train_xgboost(X, y)

    if HAS_SHAP:
        # Use subset for SHAP (faster)
        if len(X) > background_samples:
            bg = X.sample(n=background_samples, random_state=42)
        else:
            bg = X
        explainer = shap.TreeExplainer(model, bg)
        shap_values = explainer.shap_values(X)
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
    else:
        # Fallback: XGBoost feature importance
        imp = model.feature_importances_
        mean_abs_shap = np.array(imp)

    channel_mask = [c in CHANNEL_FEATURE_COLS for c in X.columns]
    channel_shap = pd.DataFrame({
        "channel": [c.replace("touches_", "") for c in X.columns[channel_mask]],
        "mean_abs_shap": mean_abs_shap[channel_mask],
    })
    total = channel_shap["mean_abs_shap"].sum()
    if total == 0:
        total = 1
    channel_shap["share"] = channel_shap["mean_abs_shap"] / total
    channel_shap["credit"] = channel_shap["mean_abs_shap"]
    channel_shap["model"] = "shap" if HAS_SHAP else "feature_importance"
    channel_shap = channel_shap.rename(columns={"channel": "channel_name"})
    return channel_shap[["channel_name", "credit", "share", "model"]]


def compare_attribution_models() -> pd.DataFrame:
    """Compare all three attribution models side-by-side."""
    last = last_touch_attribution()
    first = first_touch_attribution()
    shap_df = shap_attribution()

    # Pivot for comparison
    all_channels = sorted(
        set(last["channel_name"].tolist() + first["channel_name"].tolist() + shap_df["channel_name"].tolist())
    )
    comparison = pd.DataFrame({"channel": all_channels})
    comparison = comparison.merge(
        last[["channel_name", "share"]].rename(columns={"share": "last_touch"}),
        left_on="channel",
        right_on="channel_name",
        how="left",
    ).drop(columns=["channel_name"])
    comparison = comparison.merge(
        first[["channel_name", "share"]].rename(columns={"share": "first_touch"}),
        left_on="channel",
        right_on="channel_name",
        how="left",
    ).drop(columns=["channel_name"])
    comparison = comparison.merge(
        shap_df[["channel_name", "share"]].rename(columns={"share": "model_based"}),
        left_on="channel",
        right_on="channel_name",
        how="left",
    ).drop(columns=["channel_name"])

    comparison = comparison.fillna(0)
    return comparison
