
"""Shared feature engineering for churn prediction and retention scoring."""

import pandas as pd

REFERENCE_DATE = pd.Timestamp("2026-03-31")
START_DATE = pd.Timestamp("2025-10-01")


def build_recharge_features(subscribers, recharges):
    recharge_data = recharges.copy()

    recharge_data["recharge_date"] = pd.to_datetime(
        recharge_data["recharge_date"], errors="coerce"
    )

    recharge_data = recharge_data[
        (recharge_data["recharge_date"] >= START_DATE)
        & (recharge_data["recharge_date"] <= REFERENCE_DATE)
    ].copy()

    success_counts = (
        recharge_data[recharge_data["status"] == "success"]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    failed_counts = (
        recharge_data[recharge_data["status"] == "failed"]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    features = subscribers[["subscriber_id"]].copy()

    features = features.merge(
        success_counts, on="subscriber_id", how="left"
    )
    features = features.merge(
        failed_counts, on="subscriber_id", how="left"
    )

    features[["n_success_6m", "n_failed_6m"]] = (
        features[["n_success_6m", "n_failed_6m"]]
        .fillna(0)
        .astype(int)
    )

    last_success = (
        recharge_data[recharge_data["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
        .rename("last_success_date")
    )

    features = features.merge(
        last_success, on="subscriber_id", how="left"
    )

    features["recency_days"] = (
        REFERENCE_DATE - features["last_success_date"]
    ).dt.days

    return features[
        [
            "subscriber_id",
            "n_success_6m",
            "n_failed_6m",
            "recency_days",
        ]
    ]


def build_model_feature_row(connection, subscriber_id):
    subscribers = pd.read_sql_query(
        """
        SELECT
            subscriber_id,
            city,
            plan_id,
            tenure_months,
            age,
            payment_mode,
            auto_renew,
            add_on_count,
            monthly_recharge_inr,
            hours_watched_per_week,
            hd_hours_per_week,
            sports_hours_per_week,
            channels_watched,
            support_calls_90d
        FROM subscribers
        WHERE subscriber_id = ?
        """,
        connection,
        params=(subscriber_id,),
    )

    if subscribers.empty:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    recharges = pd.read_sql_query(
        """
        SELECT subscriber_id, recharge_date, status
        FROM recharges
        WHERE subscriber_id = ?
          AND DATE(recharge_date)
              BETWEEN '2025-10-01' AND '2026-03-31'
        """,
        connection,
        params=(subscriber_id,),
    )

    recharge_features = build_recharge_features(
        subscribers, recharges
    )

    model_row = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left",
    )

    model_row = model_row.replace({None: float("nan")})

    return model_row
