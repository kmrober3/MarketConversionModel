"""
Data ingestion pipeline for multi-channel marketing event data.

Supports:
- CSV import (Kaggle, GA export format)
- Synthetic sample data generation for demos
"""
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import random

from sqlalchemy.orm import sessionmaker
from schema import init_db, get_engine, Channel, User, Session, Event, Conversion
from config import DATA_DIR


# Standard channel definitions
CHANNELS = [
    {"channel_name": "paid_search", "channel_type": "paid"},
    {"channel_name": "paid_social", "channel_type": "paid"},
    {"channel_name": "email", "channel_type": "owned"},
    {"channel_name": "organic_search", "channel_type": "organic"},
    {"channel_name": "organic_social", "channel_type": "organic"},
    {"channel_name": "direct", "channel_type": "direct"},
    {"channel_name": "referral", "channel_type": "referral"},
    {"channel_name": "display", "channel_type": "paid"},
]


def generate_sample_data(n_users: int = 5000, n_conversions: int = 500) -> pd.DataFrame:
    """
    Generate synthetic multi-touch attribution data.
    Realistic touchpoint sequences with conversion outcomes.
    Adds signal: paid_search and email boost conversion; direct overrepresented in non-converters.
    """
    random.seed(42)
    channels = [c["channel_name"] for c in CHANNELS]
    high_intent = ["paid_search", "email", "organic_search"]
    low_intent = ["direct", "display"]

    users = []
    for i in range(n_users):
        user_id = f"u_{i:06d}"
        n_touches = random.choices([1, 2, 3, 4, 5], weights=[15, 30, 30, 15, 10])[0]
        base_time = datetime.now() - timedelta(days=random.randint(1, 90))
        touch_times = sorted(
            [
                base_time + timedelta(days=random.randint(0, 30), hours=random.randint(0, 23))
                for _ in range(n_touches)
            ]
        )
        # Add conversion signal: more high-intent channels -> higher conversion odds
        if random.random() < 0.15:
            touch_channels = random.choices(high_intent, k=n_touches, weights=[3, 2, 1])
        elif random.random() < 0.3:
            touch_channels = random.choices(low_intent + ["organic_social"], k=n_touches)
        else:
            touch_channels = random.choices(channels, k=n_touches)
        high_intent_count = sum(1 for c in touch_channels if c in high_intent)
        conv_prob = min(0.95, 0.05 + high_intent_count * 0.12 + n_touches * 0.02)
        converted = random.random() < conv_prob
        conv_value = round(random.uniform(29, 299), 2) if converted else 0

        users.append({
            "user_id": user_id,
            "touch_times": touch_times,
            "touch_channels": touch_channels,
            "converted": converted,
            "conversion_value": conv_value,
        })

    rows = []
    for u in users:
        for j, (t, ch) in enumerate(zip(u["touch_times"], u["touch_channels"])):
            rows.append({
                "user_id": u["user_id"],
                "touch_order": j + 1,
                "channel": ch,
                "touch_timestamp": t,
                "converted": u["converted"],
                "conversion_value": u["conversion_value"],
            })
    return pd.DataFrame(rows)


def load_from_csv(path: Path) -> pd.DataFrame:
    """
    Load touchpoint data from CSV.
    Expected columns: user_id, channel, touch_timestamp (or similar).
    """
    df = pd.read_csv(path)
    # Normalize column names
    col_map = {
        "user_id": "user_id",
        "User ID": "user_id",
        "user": "user_id",
        "channel": "channel",
        "Channel": "channel",
        "source": "channel",
        "touch_timestamp": "touch_timestamp",
        "timestamp": "touch_timestamp",
        "date": "touch_timestamp",
        "converted": "converted",
        "conversion": "converted",
        "conversion_value": "conversion_value",
        "value": "conversion_value",
    }
    df = df.rename(columns={c: col_map[c] for c in df.columns if c in col_map})
    if "touch_timestamp" in df.columns:
        df["touch_timestamp"] = pd.to_datetime(df["touch_timestamp"])
    return df


def ingest_to_db(df: pd.DataFrame) -> None:
    """Insert touchpoint dataframe into relational schema."""
    engine = get_engine()
    init_db()

    SessionLocal = sessionmaker(bind=engine, autoflush=False)
    db = SessionLocal()

    try:
        for ch in CHANNELS:
            existing = db.query(Channel).filter(Channel.channel_name == ch["channel_name"]).first()
            if not existing:
                db.add(Channel(**ch))
        db.commit()

        channel_objs = {c.channel_name: c.id for c in db.query(Channel).all()}

        for user_id, grp in df.groupby("user_id"):
            grp = grp.sort_values("touch_timestamp")
            user = db.query(User).filter(User.user_id == user_id).first()
            if not user:
                user = User(
                    user_id=user_id,
                    first_seen=grp["touch_timestamp"].min().to_pydatetime(),
                    total_sessions=len(grp),
                )
                db.add(user)
                db.flush()
            else:
                user.total_sessions = len(grp)
                db.flush()

            conv_val = grp["conversion_value"].iloc[0] if "conversion_value" in grp.columns else 0
            converted = grp["converted"].iloc[0] if "converted" in grp.columns else False

            for idx, row in grp.iterrows():
                ch_name = row.get("channel", "direct")
                ch_id = channel_objs.get(ch_name, channel_objs["direct"])
                sess = Session(
                    session_id=f"{user_id}_{idx}",
                    user_id=user.id,
                    channel_id=ch_id,
                    started_at=row["touch_timestamp"].to_pydatetime(),
                    pages_viewed=1,
                )
                db.add(sess)
                db.flush()

            if converted:
                conv_time = grp["touch_timestamp"].max().to_pydatetime()
                conv = Conversion(
                    user_id=user.id,
                    conversion_type="purchase",
                    value=conv_val,
                    occurred_at=conv_time,
                )
                db.add(conv)
        db.commit()
    finally:
        db.close()


def run_ingestion(csv_path: Path | None = None, use_sample: bool = True) -> None:
    """Main ingestion entry point."""
    if csv_path and csv_path.exists():
        df = load_from_csv(csv_path)
    elif use_sample:
        df = generate_sample_data(n_users=5000, n_conversions=500)
        sample_path = DATA_DIR / "sample_touchpoints.csv"
        df.to_csv(sample_path, index=False)
        print(f"Generated sample data: {sample_path}")
    else:
        raise ValueError("Provide csv_path or use_sample=True")

    ingest_to_db(df)
    print("Ingestion complete.")


if __name__ == "__main__":
    run_ingestion()
