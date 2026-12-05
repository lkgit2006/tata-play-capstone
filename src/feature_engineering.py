from pathlib import Path
import pandas as pd

# Project folder
ROOT = Path(__file__).resolve().parents[1]

# Load cleaned datasets
subscribers = pd.read_csv(ROOT / "data" / "clean" / "subscribers.csv")
recharges = pd.read_csv(ROOT / "data" / "clean" / "recharges.csv")

# Convert recharge dates into datetime format
recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])

# Reference date for feature calculation
REFERENCE_DATE = pd.Timestamp("2026-03-31")

print("Subscribers loaded:", len(subscribers))
print("Recharges loaded:", len(recharges))
print("Reference date:", REFERENCE_DATE.date())
# Filter recharges within the 6-month observation period
six_month_recharges = recharges[
    (recharges["recharge_date"] >= "2025-10-01") &
    (recharges["recharge_date"] <= REFERENCE_DATE)
].copy()

# Count successful recharges per subscriber
success_counts = (
    six_month_recharges[six_month_recharges["status"] == "success"]
    .groupby("subscriber_id")
    .size()
    .rename("n_success_6m")
)

# Count failed recharges per subscriber
failed_counts = (
    six_month_recharges[six_month_recharges["status"] == "failed"]
    .groupby("subscriber_id")
    .size()
    .rename("n_failed_6m")
)

# Merge counts into subscriber dataset
features = subscribers[["subscriber_id"]].copy()

features = features.merge(
    success_counts,
    on="subscriber_id",
    how="left"
)

features = features.merge(
    failed_counts,
    on="subscriber_id",
    how="left"
)

# Subscribers without matching records receive zero counts
features[["n_success_6m", "n_failed_6m"]] = (
    features[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
)

print("\nRecharge count features:")
print(features.head(10).to_string(index=False))
# Find each subscriber's most recent successful recharge
last_success = (
    six_month_recharges[
        six_month_recharges["status"] == "success"
    ]
    .groupby("subscriber_id")["recharge_date"]
    .max()
    .rename("last_success_date")
)

# Add last successful recharge date
features = features.merge(
    last_success,
    on="subscriber_id",
    how="left"
)

# Calculate recency in days
features["recency_days"] = (
    REFERENCE_DATE - features["last_success_date"]
).dt.days

print("\nRecency feature:")
print(
    features[
        ["subscriber_id", "last_success_date", "recency_days"]
    ].head(10).to_string(index=False)
)

print("\nMissing recency values:", features["recency_days"].isna().sum())
# Merge recharge features with subscriber information
model_data = subscribers.merge(
    features[
        ["subscriber_id", "n_success_6m", "n_failed_6m", "recency_days"]
    ],
    on="subscriber_id",
    how="left"
)

print("\nFinal model dataset:")
print("Shape:", model_data.shape)

print("\nNew feature columns:")
print(
    model_data[
        ["n_success_6m", "n_failed_6m", "recency_days"]
    ].describe()
)

print("\nMissing values in new features:")
print(
    model_data[
        ["n_success_6m", "n_failed_6m", "recency_days"]
    ].isna().sum()
)
# Save feature-engineered dataset
OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_path = OUTPUT_DIR / "model_data.csv"
model_data.to_csv(output_path, index=False)

print("\nFeature-engineered dataset saved to:", output_path)