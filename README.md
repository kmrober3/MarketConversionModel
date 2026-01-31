# Marketing Attribution + Predictive Conversion Modeling

Built an end-to-end marketing attribution and conversion prediction pipeline using SQL and Python, applying model-based attribution to quantify channel impact and deliver data-driven budget recommendations.

---

## Business Problem

Marketing teams invest across multiple channels (paid search, email, social, organic, etc.) but often rely on **last-touch attribution**, which credits 100% of a conversion to the final touchpoint. This undervalues channels that nurture customers earlier in the journey and overvalues closing channels.

**Goals:**
- Quantify true channel contribution using multi-touch attribution
- Predict conversion probability from user journey features
- Produce actionable budget recommendations for leadership

---

## Data Model

```mermaid
erDiagram
    USERS ||--o{ SESSIONS : has
    USERS ||--o{ CONVERSIONS : has
    CHANNELS ||--o{ SESSIONS : "received via"
    SESSIONS ||--o{ EVENTS : contains

    USERS {
        int id PK
        string user_id UK
        datetime first_seen
        int total_sessions
    }

    CHANNELS {
        int id PK
        string channel_name UK
        string channel_type
    }

    SESSIONS {
        int id PK
        string session_id
        int user_id FK
        int channel_id FK
        datetime started_at
        datetime ended_at
        float duration_seconds
        int pages_viewed
    }

    EVENTS {
        int id PK
        int session_id FK
        string event_type
        datetime occurred_at
        text properties
    }

    CONVERSIONS {
        int id PK
        int user_id FK
        string conversion_type
        float value
        datetime occurred_at
    }
```

**Entity overview:**
- **users** — Unique customers; links sessions and conversions
- **sessions** — Touchpoints (each session = one channel interaction)
- **events** — Granular events within sessions (page views, clicks)
- **conversions** — Purchase/signup outcomes with value
- **channels** — Marketing channel definitions (paid, organic, direct, etc.)

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.9+ |
| Data | pandas, SQLAlchemy |
| Database | SQLite (or Postgres) |
| Models | scikit-learn, XGBoost |
| Attribution | SHAP |
| Viz | matplotlib, seaborn |

---

## Pipeline

```
Data → Ingest → Relational DB → SQL Feature Aggregation → Models → Attribution → Insights
```

1. **Ingest** — Load multi-channel touchpoint data (CSV or synthetic)
2. **Schema** — Store in `users`, `sessions`, `events`, `conversions`, `channels`
3. **Features** — SQL joins: touch count, time-to-conversion, channel mix per user
4. **Models** — Baseline: Logistic Regression; Advanced: XGBoost
5. **Attribution** — Last-touch, First-touch, Model-based (SHAP)
6. **Insights** — Channel lift, funnel position, recommendations

---

## Model Results

| Model | AUC-ROC |
|-------|---------|
| Logistic Regression (baseline) | ~0.75 |
| XGBoost | ~0.80+ |

*(Exact values depend on dataset; run pipeline for your data.)*

### Feature Importance (SHAP)

Channel touch counts drive conversion probability. Model-based attribution assigns credit proportionally to each channel’s impact on the predicted conversion.

---

## Attribution Comparison

![Attribution Comparison](results/attribution_comparison.png)

*Last-touch vs First-touch vs Model-based (SHAP) attribution by channel.*

![Channel Lift](results/channel_lift.png)

*Conversion probability lift (%) by channel vs. baseline.*

---

## Recommendations for Leadership

1. **Invest in high-impact channels** — Use SHAP-based attribution, not last-touch, for budget allocation. Channels like Paid Search and Email often show higher true impact under model-based attribution.
2. **Channel-specific insight** — e.g., *"Paid Search increases conversion probability by X%"* — comes from comparing conversion rates for users with vs. without each channel.
3. **Funnel awareness** — e.g., *"Email performs best early in the funnel"* — identify which channels drive awareness vs. conversion.
4. **Use conversion propensity for targeting** — XGBoost scores enable lookalike audiences and budget pacing.
5. **Revisit attribution quarterly** — Re-train on fresh data as mix and behavior change.

---

## Usage

```bash
# Install
pip install -r requirements.txt

# Run full pipeline (generates sample data if none provided)
python run_pipeline.py
```

### Custom Data

Place a CSV with columns: `user_id`, `channel`, `touch_timestamp`, `converted`, `conversion_value` in `data/`, then:

```python
from ingest import run_ingestion
run_ingestion(csv_path=Path("data/your_data.csv"), use_sample=False)
```

---

## Dataset Options

- **Synthetic** — Built-in generator for demos
- **Kaggle** — Marketing Funnel, Customer Journey, Attribution datasets
- **Google Analytics** — BigQuery export (adapt `ingest.py` for schema)

---

## Project Structure

```
MarketingConversionModel/
├── config.py          # Paths, DB config
├── schema.py          # SQLAlchemy models
├── ingest.py          # Data ingestion
├── features.py        # SQL feature aggregation
├── models.py          # Logistic Regression + XGBoost
├── attribution.py     # Last/First-touch + SHAP
├── insights.py        # Recommendations
├── visualize.py       # Charts
├── run_pipeline.py    # Main entry point
├── data/              # DB + CSVs
├── models/            # Saved model artifacts
├── results/           # Charts
└── README.md
```
