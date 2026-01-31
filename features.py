"""
SQL-based feature aggregation for conversion prediction.

Joins touchpoints into user journeys and computes:
- Touch count per channel
- Time to conversion
- Channel mix (diversity, sequence)
"""
import pandas as pd
from sqlalchemy import text

from schema import get_engine


JOURNEY_QUERY = """
-- Join touchpoints into user journeys with channel info
SELECT
    u.user_id,
    u.id AS user_pk,
    s.id AS session_id,
    s.started_at,
    c.channel_name,
    s.pages_viewed,
    CASE WHEN conv.id IS NOT NULL THEN 1 ELSE 0 END AS converted,
    COALESCE(conv.value, 0) AS conversion_value,
    conv.occurred_at AS conversion_time
FROM users u
LEFT JOIN sessions s ON s.user_id = u.id
LEFT JOIN channels c ON s.channel_id = c.id
LEFT JOIN conversions conv ON conv.user_id = u.id
ORDER BY u.user_id, s.started_at
"""

FEATURE_AGG_QUERY = """
-- Aggregate user-level features for modeling
WITH journey AS (
    SELECT
        u.user_id,
        s.started_at,
        c.channel_name,
        conv.value AS conversion_value,
        conv.occurred_at AS conversion_time,
        CASE WHEN conv.id IS NOT NULL THEN 1 ELSE 0 END AS converted
    FROM users u
    LEFT JOIN sessions s ON s.user_id = u.id
    LEFT JOIN channels c ON s.channel_id = c.id
    LEFT JOIN conversions conv ON conv.user_id = u.id
),
user_touches AS (
    SELECT
        user_id,
        COUNT(*) AS touch_count,
        COUNT(DISTINCT channel_name) AS channel_diversity,
        MIN(started_at) AS first_touch,
        MAX(started_at) AS last_touch,
        MAX(converted) AS converted,
        MAX(conversion_value) AS conversion_value,
        MAX(conversion_time) AS conversion_time
    FROM journey
    GROUP BY user_id
),
channel_touches AS (
    SELECT
        user_id,
        channel_name,
        COUNT(*) AS channel_touch_count,
        MIN(started_at) AS channel_first_touch
    FROM journey
    GROUP BY user_id, channel_name
),
channel_pivot AS (
    SELECT
        user_id,
        MAX(CASE WHEN channel_name = 'paid_search' THEN channel_touch_count ELSE 0 END) AS touches_paid_search,
        MAX(CASE WHEN channel_name = 'paid_social' THEN channel_touch_count ELSE 0 END) AS touches_paid_social,
        MAX(CASE WHEN channel_name = 'email' THEN channel_touch_count ELSE 0 END) AS touches_email,
        MAX(CASE WHEN channel_name = 'organic_search' THEN channel_touch_count ELSE 0 END) AS touches_organic_search,
        MAX(CASE WHEN channel_name = 'organic_social' THEN channel_touch_count ELSE 0 END) AS touches_organic_social,
        MAX(CASE WHEN channel_name = 'direct' THEN channel_touch_count ELSE 0 END) AS touches_direct,
        MAX(CASE WHEN channel_name = 'referral' THEN channel_touch_count ELSE 0 END) AS touches_referral,
        MAX(CASE WHEN channel_name = 'display' THEN channel_touch_count ELSE 0 END) AS touches_display
    FROM channel_touches
    GROUP BY user_id
)
SELECT
    ut.user_id,
    ut.touch_count,
    ut.channel_diversity,
    JULIANDAY(ut.last_touch) - JULIANDAY(ut.first_touch) AS journey_duration_days,
    CASE WHEN ut.converted = 1 THEN JULIANDAY(ut.conversion_time) - JULIANDAY(ut.first_touch) ELSE NULL END AS time_to_conversion_days,
    ut.converted,
    ut.conversion_value,
    COALESCE(cp.touches_paid_search, 0) AS touches_paid_search,
    COALESCE(cp.touches_paid_social, 0) AS touches_paid_social,
    COALESCE(cp.touches_email, 0) AS touches_email,
    COALESCE(cp.touches_organic_search, 0) AS touches_organic_search,
    COALESCE(cp.touches_organic_social, 0) AS touches_organic_social,
    COALESCE(cp.touches_direct, 0) AS touches_direct,
    COALESCE(cp.touches_referral, 0) AS touches_referral,
    COALESCE(cp.touches_display, 0) AS touches_display
FROM user_touches ut
LEFT JOIN channel_pivot cp ON ut.user_id = cp.user_id
"""


def get_journey_df() -> pd.DataFrame:
    """Raw touchpoint-level journey data."""
    engine = get_engine()
    return pd.read_sql(text(JOURNEY_QUERY), engine)


def get_feature_matrix() -> pd.DataFrame:
    """User-level feature matrix for modeling."""
    engine = get_engine()
    df = pd.read_sql(text(FEATURE_AGG_QUERY), engine)
    df["time_to_conversion_days"] = df["time_to_conversion_days"].fillna(df["journey_duration_days"])
    return df


def get_model_features() -> tuple[pd.DataFrame, pd.Series]:
    """
    Return (X, y) for modeling.
    X: numeric features, y: binary conversion.
    """
    df = get_feature_matrix()
    feature_cols = [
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
    X = df[feature_cols].fillna(0)
    y = df["converted"].astype(int)
    return X, y
