"""
Visualization for attribution and conversion insights.

1–2 charts max per spec.
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import RESULTS_DIR
from attribution import compare_attribution_models
from insights import generate_recommendations


def plot_attribution_comparison(save: bool = True) -> str:
    """
    Bar chart: Last-touch vs First-touch vs Model-based attribution by channel.
    """
    df = compare_attribution_models()
    df_melt = df.melt(
        id_vars="channel",
        value_vars=["last_touch", "first_touch", "model_based"],
        var_name="Model",
        value_name="Attribution Share",
    )
    df_melt["channel"] = df_melt["channel"].str.replace("_", " ").str.title()

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=df_melt,
        x="channel",
        y="Attribution Share",
        hue="Model",
        ax=ax,
        palette="Set2",
    )
    ax.set_title("Channel Attribution: Last-Touch vs First-Touch vs Model-Based (SHAP)")
    ax.set_xlabel("Channel")
    ax.set_ylabel("Attribution Share")
    ax.legend(title="Attribution Model")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    path = RESULTS_DIR / "attribution_comparison.png"
    if save:
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close()
    return str(path)


def plot_channel_lift(save: bool = True) -> str:
    """Horizontal bar chart: Conversion lift % by channel."""
    recs = generate_recommendations()
    df = recs["lift"]
    df["channel"] = df["channel"].str.replace("_", " ").str.title()

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#2ecc71" if x > 0 else "#e74c3c" for x in df["lift_pct"]]
    ax.barh(df["channel"], df["lift_pct"], color=colors)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_title("Conversion Probability Lift by Channel (%)")
    ax.set_xlabel("Lift vs. Baseline (%)")
    ax.set_ylabel("Channel")
    plt.tight_layout()

    path = RESULTS_DIR / "channel_lift.png"
    if save:
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close()
    return str(path)


def run_all_visualizations():
    """Generate both charts."""
    plot_attribution_comparison()
    plot_channel_lift()
