
from pathlib import Path
import pandas as pd

# Project folders
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

# Load raw tables
subscribers = pd.read_csv(RAW / "subscribers.csv")
recharges = pd.read_csv(RAW / "recharges.csv")
plans = pd.read_csv(RAW / "plans.csv")

# Audit function
def audit_table(df, name):
    print(f"\n{'=' * 60}")
    print(f"AUDIT: {name}")
    print(f"{'=' * 60}")

    print("\nShape:", df.shape)

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    missing = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percentage": (df.isna().mean() * 100).round(2)
    })
    print(missing)

# Audit subscribers and recharges
audit_table(subscribers, "SUBSCRIBERS")
audit_table(recharges, "RECHARGES")

# Required reference checks
print("\nSUBSCRIBER REFERENCE CHECKS")
print("Exact duplicates:", subscribers.duplicated().sum())
print("Distinct subscriber IDs:", subscribers["subscriber_id"].nunique())
print("Blank ages:", subscribers["age"].isna().sum())
print("Ages outside 10-100:",
      ((subscribers["age"] < 10) | (subscribers["age"] > 100)).sum())
print("Blank payment modes:", subscribers["payment_mode"].isna().sum())
print("Distinct raw cities:", subscribers["city"].nunique())
print("Distinct auto_renew spellings:", subscribers["auto_renew"].nunique())
print("Blank next-cycle recharge:", subscribers["next_cycle_recharge_inr"].isna().sum())

print("\nRECHARGE REFERENCE CHECKS")
print("Exact duplicates:", recharges.duplicated().sum())
print("Distinct recharge IDs:", recharges["recharge_id"].nunique())
print("Non-numeric amounts:",
      pd.to_numeric(recharges["amount_inr"], errors="coerce").isna().sum())
print("Distinct raw statuses:", recharges["status"].nunique())

known_ids = set(subscribers["subscriber_id"])
print("Unknown subscriber IDs:",
      (~recharges["subscriber_id"].isin(known_ids)).sum())
# ==========================================
# PART A: DATA CLEANING
# ==========================================

# 1. Clean subscribers
subscribers_clean = subscribers.drop_duplicates().copy()

# Standardize city names
city_mapping = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "madras": "Chennai",
    "chennai": "Chennai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune"
}

subscribers_clean["city"] = (
    subscribers_clean["city"]
    .str.strip()
    .str.lower()
    .map(city_mapping)
)

# Standardize auto_renew
subscribers_clean["auto_renew"] = (
    subscribers_clean["auto_renew"]
    .str.strip()
    .str.lower()
    .map({"yes": "Yes", "y": "Yes", "no": "No", "n": "No"})
)

# Convert invalid ages to missing values
subscribers_clean["age"] = pd.to_numeric(
    subscribers_clean["age"], errors="coerce"
)

subscribers_clean.loc[
    ~subscribers_clean["age"].between(10, 100), "age"
] = pd.NA

print("\nCLEANED SUBSCRIBERS")
print("Shape:", subscribers_clean.shape)
print("\nCity counts:")
print(subscribers_clean["city"].value_counts().sort_index())
print("\nAuto-renew counts:")
print(subscribers_clean["auto_renew"].value_counts())
print("\nMissing ages:", subscribers_clean["age"].isna().sum())
print("Missing payment modes:", subscribers_clean["payment_mode"].isna().sum())
# ==========================================
# 2. CLEAN RECHARGES
# ==========================================

# Remove exact duplicates
recharges_clean = recharges.drop_duplicates().copy()

# Remove records with unknown subscriber IDs
known_subscriber_ids = set(subscribers_clean["subscriber_id"])

recharges_clean = recharges_clean[
    recharges_clean["subscriber_id"].isin(known_subscriber_ids)
].copy()

# Standardize status
recharges_clean["status"] = (
    recharges_clean["status"].str.strip().str.lower()
)

# Convert amount to numeric
recharges_clean["amount_inr"] = pd.to_numeric(
    recharges_clean["amount_inr"], errors="coerce"
)

# Rebuild invalid amounts using subscriber monthly recharge
monthly_amounts = subscribers_clean.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

invalid_amounts = recharges_clean["amount_inr"].isna()

recharges_clean.loc[invalid_amounts, "amount_inr"] = (
    recharges_clean.loc[invalid_amounts, "subscriber_id"]
    .map(monthly_amounts)
)

# Parse recharge dates
recharges_clean["recharge_date"] = pd.to_datetime(
    recharges_clean["recharge_date"], errors="coerce"
)

print("\nCLEANED RECHARGES")
print("Shape:", recharges_clean.shape)
print("\nStatus counts:")
print(recharges_clean["status"].value_counts())
print("\nAmounts rebuilt:", invalid_amounts.sum())
print(
    "Remaining missing amounts:",
    recharges_clean["amount_inr"].isna().sum()
)
print(
    "Successful recharge revenue:",
    recharges_clean.loc[
        recharges_clean["status"] == "success", "amount_inr"
    ].sum()
)
# ==========================================
# 3. SAVE CLEANED DATASETS
# ==========================================

CLEAN_DIR = ROOT / "data" / "clean"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# Save cleaned subscribers
subscribers_clean.to_csv(
    CLEAN_DIR / "subscribers.csv", index=False
)

# Save cleaned recharges
recharges_clean.to_csv(
    CLEAN_DIR / "recharges.csv", index=False
)

# Copy plans without modifying its contents
plans.to_csv(
    CLEAN_DIR / "plans.csv", index=False
)

print("\nCLEANED FILES SAVED")
print("Subscribers:", CLEAN_DIR / "subscribers.csv")
print("Recharges:", CLEAN_DIR / "recharges.csv")
print("Plans:", CLEAN_DIR / "plans.csv")
# ==========================================
# 4. CREATE SQLITE DATABASE
# ==========================================

import sqlite3

DB_PATH = ROOT / "data" / "tataplay.db"

# Connect to the database (creates it if it doesn't exist)
connection = sqlite3.connect(DB_PATH)

# Write the three cleaned DataFrames into SQLite tables
subscribers_clean.to_sql(
    "subscribers", connection, if_exists="replace", index=False
)

recharges_clean.to_sql(
    "recharges", connection, if_exists="replace", index=False
)

plans.to_sql(
    "plans", connection, if_exists="replace", index=False
)

# Verify tables
cursor = connection.cursor()

cursor.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
)

print("\nSQLITE DATABASE CREATED")
print("Database:", DB_PATH)
print("Tables:", cursor.fetchall())

connection.close()