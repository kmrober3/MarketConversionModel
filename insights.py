"""
Business insights from attribution and conversion models.

Produces actionable recommendations for marketing spend.
"""
import pandas as pd
import numpy as np

from features import get_feature_matrix, get_journey_df
from attribution import last_touch_attribution, first_touch_attribution, shap_attribution, compare_attribution_models
from models import train_baseline, train_xgboost, get_model_features


def compute_channel_lift(X: pd.DataFrame, y: pd.Series, model) -> pd.DataFrame:
    """
    Compare conversion probability with/without each channel.
    "Paid Search increases conversion probability by X%"
    """
    base_proba = model.predict_proba(X)[:, 1].mean()

    channel_cols = [c for c in X.columns if c.startswith("touches_")]
    lifts = []
    for col in channel_cols:
        # Users with at least 1 touch on this channel
        mask = X[col] >= 1
        if mask.sum() < 10:
            continue
        channel_proba = model.predict_proba(X[mask])[:, 1].mean()
        lift_pct = ((channel_proba - base_proba) / base_proba * 100) if base_proba > 0 else 0
        channel_name = col.replace("touches_", "")
        lifts.append({
            "channel": channel_name,
            "lift_pct": lift_pct,
            "conv_rate_with": channel_proba,
            "conv_rate_overall": base_proba,
        })
    return pd.DataFrame(lifts).sort_values("lift_pct", ascending=False)


def funnel_position_analysis() -> pd.DataFrame:
    """
    Which channels perform best early vs late in funnel?
    "Email performs best early in the funnel"
    """
    df = get_journey_df()
    df = df[df["converted"] == 1].copy()
    df["touch_order"] = df.groupby("user_id").cumcount() + 1
    # Early = 1-2, Late = 3+
    df["funnel_stage"] = np.where(df["touch_order"] <= 2, "early", "late")
    stage_conv = df.groupby(["channel_name", "funnel_stage"]).size().unstack(fill_value=0)
    stage_conv["early_share"] = stage_conv["early"] / (stage_conv["early"] + stage_conv["late"])
    stage_conv = stage_conv.sort_values("early_share", ascending=False)
    return stage_conv.reset_index()


def generate_recommendations() -> dict:
    """Produce leadership-ready recommendations."""
    X, y = get_model_features()
    _, baseline_metrics = train_baseline(X, y)
    xgb_model, xgb_metrics = train_xgboost(X, y)

    lift_df = compute_channel_lift(X, y, xgb_model)
    funnel_df = funnel_position_analysis()
    attr_compare = compare_attribution_models()

    # Top 3 channels by SHAP
    shap_df = shap_attribution(model=xgb_model, X=X)
    top_channels = shap_df.nlargest(3, "share")["channel_name"].tolist()

    # Top lift
    top_lift = lift_df.iloc[0]
    lift_stmt = (
        f"{top_lift['channel'].replace('_', ' ').title()} increases conversion probability "
        f"by {top_lift['lift_pct']:.1f}% (vs. baseline {top_lift['conv_rate_overall']:.2%})"
    )

    # Early funnel
    early_best = funnel_df.loc[funnel_df["early_share"].idxmax()]
    funnel_stmt = (
        f"{early_best['channel_name'].replace('_', ' ').title()} performs best early in the funnel "
        f"({early_best['early_share']:.0%} of its touches occur in first 2 steps)"
    )

    recommendations = [
        f"1. INVEST: Prioritize budget for {', '.join(c.replace('_', ' ') for c in top_channels[:2])} - model-based attribution shows highest impact.",
        f"2. INSIGHT: {lift_stmt}",
        f"3. FUNNEL: {funnel_stmt}",
        "4. ATTRIBUTION: Use model-based (SHAP) over last-touch for budget allocation - it captures full journey influence.",
        f"5. MODEL: XGBoost AUC = {xgb_metrics['auc']:.3f}; use for conversion propensity scoring and targeting.",
    ]

    return {
        "recommendations": recommendations,
        "lift": lift_df,
        "funnel": funnel_df,
        "attribution": attr_compare,
        "metrics": {
            "baseline_auc": baseline_metrics["auc"],
            "xgboost_auc": xgb_metrics["auc"],
        },
    }
