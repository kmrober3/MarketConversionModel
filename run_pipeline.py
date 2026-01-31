"""
End-to-end marketing attribution and conversion prediction pipeline.

Usage:
    python run_pipeline.py
"""
from pathlib import Path

from ingest import run_ingestion
from schema import init_db
from features import get_feature_matrix, get_model_features
from models import train_baseline, train_xgboost
from attribution import last_touch_attribution, first_touch_attribution, shap_attribution, compare_attribution_models
from insights import generate_recommendations
from visualize import run_all_visualizations

from config import DATA_DIR


def main():
    print("=" * 60)
    print("Marketing Attribution + Conversion Prediction Pipeline")
    print("=" * 60)

    # 1. Ingest
    print("\n[1/6] Ingesting data...")
    run_ingestion(csv_path=None, use_sample=True)

    # 2. Feature matrix
    print("\n[2/6] Building feature matrix...")
    X, y = get_model_features()
    print(f"  Users: {len(X)}, Features: {X.shape[1]}, Conversion rate: {y.mean():.2%}")

    # 3. Models
    print("\n[3/6] Training models...")
    _, baseline_m = train_baseline(X, y)
    _, xgb_m = train_xgboost(X, y)
    print(f"  Logistic Regression AUC: {baseline_m['auc']:.3f}")
    print(f"  XGBoost AUC:             {xgb_m['auc']:.3f}")

    # 4. Attribution
    print("\n[4/6] Computing attribution...")
    last = last_touch_attribution()
    first = first_touch_attribution()
    print("  Last-touch, First-touch, SHAP attribution computed.")

    # 5. Insights
    print("\n[5/6] Generating insights...")
    recs = generate_recommendations()
    for r in recs["recommendations"]:
        print(f"  {r}")

    # 6. Visualizations
    print("\n[6/6] Creating visualizations...")
    run_all_visualizations()

    print("\n" + "=" * 60)
    print("Pipeline complete. See results/ and README.md for details.")
    print("=" * 60)


if __name__ == "__main__":
    main()
