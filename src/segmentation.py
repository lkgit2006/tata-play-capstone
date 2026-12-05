
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# ============================================================
# 1. PATHS AND DATA
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

subscribers = pd.read_csv(DATA_DIR / "subscribers.csv")
test_scores = pd.read_csv(OUTPUT_DIR / "test_scores.csv")

print("=" * 65)
print("PART C: CUSTOMER SEGMENTATION AND REVENUE PREDICTION")
print("=" * 65)

print("\nSubscribers loaded:", len(subscribers))
print("Part B test scores loaded:", len(test_scores))


# ============================================================
# 2. K-MEANS CUSTOMER SEGMENTATION
# ============================================================

print("\n" + "=" * 65)
print("TASK 1: K-MEANS CLUSTERING")
print("=" * 65)

cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X_cluster = subscribers[cluster_features].copy()

if X_cluster.isnull().any().any():
    raise ValueError(
        "Missing values found in clustering features. "
        "Check the clean subscribers data before clustering."
    )

# Standardize the three clustering features.
cluster_scaler = StandardScaler()
X_cluster_scaled = cluster_scaler.fit_transform(X_cluster)

# Evaluate K values from 2 to 8.
kmeans_results = []

for k in range(2, 9):

    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_cluster_scaled)

    inertia = model.inertia_
    silhouette = silhouette_score(X_cluster_scaled, labels)

    kmeans_results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette": silhouette
    })

    print(
        f"K={k} | "
        f"Inertia={inertia:.2f} | "
        f"Silhouette={silhouette:.3f}"
    )

kmeans_table = pd.DataFrame(kmeans_results)

print("\nK-MEANS COMPARISON TABLE")
print(kmeans_table.to_string(index=False))

# K=4 is selected using the elbow, silhouette scores,
# and business interpretability specified in the assignment.
CHOSEN_K = 4

print("\nSelected K:", CHOSEN_K)

kmeans = KMeans(
    n_clusters=CHOSEN_K,
    n_init=10,
    random_state=42
)

subscribers["segment_id"] = kmeans.fit_predict(X_cluster_scaled)


# ============================================================
# 3. PROFILE AND NAME THE SEGMENTS
# ============================================================

print("\n" + "=" * 65)
print("TASK 2: SEGMENT PROFILES")
print("=" * 65)

profile = subscribers.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

print("\nSEGMENT PROFILE")
print(profile.round(3).to_string(index=False))

# Assign meaningful business names.
# At-Risk: segment with the highest observed churn rate.
# Premium: remaining segment with the highest monthly recharge.
# The other two are named using their tenure profiles.

at_risk_id = int(
    profile.loc[profile["churn_rate"].idxmax(), "segment_id"]
)

remaining = profile[
    profile["segment_id"] != at_risk_id
].copy()

premium_id = int(
    remaining.loc[
        remaining["mean_monthly_recharge"].idxmax(),
        "segment_id"
    ]
)

remaining = remaining[
    remaining["segment_id"] != premium_id
].copy()

loyal_id = int(
    remaining.loc[
        remaining["mean_tenure"].idxmax(),
        "segment_id"
    ]
)

value_id = int(
    remaining.loc[
        remaining["segment_id"] != loyal_id,
        "segment_id"
    ].iloc[0]
)

segment_names = {
    at_risk_id: "At-Risk",
    premium_id: "Premium",
    loyal_id: "Loyal",
    value_id: "Value"
}

subscribers["segment_name"] = subscribers[
    "segment_id"
].map(segment_names)

profile["segment_name"] = profile["segment_id"].map(segment_names)

print("\nNAMED SEGMENT PROFILES")
print(
    profile[
        [
            "segment_id",
            "segment_name",
            "subscriber_count",
            "mean_tenure",
            "mean_weekly_hours",
            "mean_monthly_recharge",
            "churn_rate"
        ]
    ].round(3).to_string(index=False)
)

print("\nSEGMENT NAME MAPPING")
for segment_id, name in segment_names.items():
    print(f"Segment {segment_id}: {name}")


# ============================================================
# 4. MANUAL ASSIGNMENT OF A NEW SUBSCRIBER
# ============================================================

print("\n" + "=" * 65)
print("TASK 3: MANUAL NEW-SUBSCRIBER ASSIGNMENT")
print("=" * 65)

new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [520]
})

# Scale using the already-fitted clustering scaler.
new_scaled = cluster_scaler.transform(new_subscriber)

# Calculate Euclidean distance to every centroid.
distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

print("\nDistances to each centroid:")

for cluster_id, distance in enumerate(distances):
    print(
        f"Segment {cluster_id} "
        f"({segment_names[cluster_id]}): {distance:.4f}"
    )

manual_cluster = int(np.argmin(distances))

# Confirm with the model's predict method.
predicted_cluster = int(kmeans.predict(new_scaled)[0])

print("\nManual nearest segment:", manual_cluster)
print("Manual segment name:", segment_names[manual_cluster])
print("KMeans predict result:", predicted_cluster)

if manual_cluster != predicted_cluster:
    raise AssertionError(
        "Manual nearest-centroid assignment does not match KMeans.predict."
    )

print("Manual assignment agrees with KMeans.predict!")


# ============================================================
# 5. SAVE SEGMENT ASSIGNMENTS
# ============================================================

segments_output = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
].copy()

segments_path = OUTPUT_DIR / "segments.csv"

segments_output.to_csv(
    segments_path,
    index=False
)

print("\nSaved:", segments_path)
print("Rows saved:", len(segments_output))


# ============================================================
# 6. CORRELATION AND MULTICOLLINEARITY
# ============================================================

print("\n" + "=" * 65)
print("TASK 4: CORRELATION ANALYSIS")
print("=" * 65)

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = subscribers[
    correlation_features
].corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix.round(3).to_string())

print("\nPAIRS WITH ABSOLUTE CORRELATION ABOVE 0.9")

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):

        feature_1 = correlation_features[i]
        feature_2 = correlation_features[j]

        correlation = correlation_matrix.loc[
            feature_1,
            feature_2
        ]

        if abs(correlation) > 0.9:
            print(
                f"{feature_1} - {feature_2}: "
                f"{correlation:.3f}"
            )


# ============================================================
# 7. PREPARE REVENUE PREDICTION DATA
# ============================================================

print("\n" + "=" * 65)
print("TASK 5: REVENUE PREDICTION")
print("=" * 65)

regression_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

# Only subscribers who did not churn are used to train
# the next-cycle recharge prediction models.
active_subscribers = subscribers[
    subscribers["churned"] == 0
].copy()

# Remove rows with a missing target, if any.
active_subscribers = active_subscribers.dropna(
    subset=[target]
)

X = active_subscribers[regression_features].copy()
y = active_subscribers[target].copy()

if X.isnull().any().any():
    raise ValueError(
        "Missing predictor values found in revenue model features."
    )

print("Non-churned subscribers used:", len(active_subscribers))
print("Regression features:", regression_features)

# Required 80/20 split.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nRegression training rows:", len(X_train))
print("Regression test rows:", len(X_test))


# ============================================================
# 8. LINEAR REGRESSION
# ============================================================

print("\n" + "=" * 65)
print("LINEAR REGRESSION")
print("=" * 65)

linear_pipeline = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

linear_predictions = linear_pipeline.predict(X_test)

linear_r2 = r2_score(y_test, linear_predictions)
linear_mae = mean_absolute_error(y_test, linear_predictions)
linear_rmse = np.sqrt(
    mean_squared_error(y_test, linear_predictions)
)

print("Test R2:", round(linear_r2, 4))
print("Test MAE:", round(linear_mae, 2))
print("Test RMSE:", round(linear_rmse, 2))


# ============================================================
# 9. RIDGE REGRESSION WITH GRID SEARCH
# ============================================================

print("\n" + "=" * 65)
print("RIDGE REGRESSION GRID SEARCH")
print("=" * 65)

alpha_values = [
    0.001, 0.01, 0.1, 0.5, 1,
    2, 3, 10, 30, 100
]

ridge_pipeline = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_grid = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid={
        "model__alpha": alpha_values
    },
    cv=5,
    scoring="r2",
    n_jobs=-1
)

ridge_grid.fit(X_train, y_train)

best_ridge = ridge_grid.best_estimator_

ridge_predictions = best_ridge.predict(X_test)

ridge_r2 = r2_score(y_test, ridge_predictions)
ridge_mae = mean_absolute_error(y_test, ridge_predictions)
ridge_rmse = np.sqrt(
    mean_squared_error(y_test, ridge_predictions)
)

print("Best Ridge alpha:", ridge_grid.best_params_["model__alpha"])
print("Best CV R2:", round(ridge_grid.best_score_, 4))
print("Test R2:", round(ridge_r2, 4))
print("Test MAE:", round(ridge_mae, 2))
print("Test RMSE:", round(ridge_rmse, 2))


# ============================================================
# 10. LASSO REGRESSION WITH GRID SEARCH
# ============================================================

print("\n" + "=" * 65)
print("LASSO REGRESSION GRID SEARCH")
print("=" * 65)

lasso_pipeline = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_grid = GridSearchCV(
    estimator=lasso_pipeline,
    param_grid={
        "model__alpha": alpha_values
    },
    cv=5,
    scoring="r2",
    n_jobs=-1
)

lasso_grid.fit(X_train, y_train)

best_lasso = lasso_grid.best_estimator_

lasso_predictions = best_lasso.predict(X_test)

lasso_r2 = r2_score(y_test, lasso_predictions)
lasso_mae = mean_absolute_error(y_test, lasso_predictions)
lasso_rmse = np.sqrt(
    mean_squared_error(y_test, lasso_predictions)
)

print("Best Lasso alpha:", lasso_grid.best_params_["model__alpha"])
print("Best CV R2:", round(lasso_grid.best_score_, 4))
print("Test R2:", round(lasso_r2, 4))
print("Test MAE:", round(lasso_mae, 2))
print("Test RMSE:", round(lasso_rmse, 2))


# ============================================================
# 11. REGRESSION MODEL COMPARISON
# ============================================================

print("\n" + "=" * 65)
print("REGRESSION MODEL COMPARISON")
print("=" * 65)

regression_comparison = pd.DataFrame([
    {
        "Model": "Linear Regression",
        "Best Alpha": "N/A",
        "CV R2": "N/A",
        "Test R2": linear_r2,
        "Test MAE": linear_mae,
        "Test RMSE": linear_rmse
    },
    {
        "Model": "Ridge",
        "Best Alpha": ridge_grid.best_params_["model__alpha"],
        "CV R2": ridge_grid.best_score_,
        "Test R2": ridge_r2,
        "Test MAE": ridge_mae,
        "Test RMSE": ridge_rmse
    },
    {
        "Model": "Lasso",
        "Best Alpha": lasso_grid.best_params_["model__alpha"],
        "CV R2": lasso_grid.best_score_,
        "Test R2": lasso_r2,
        "Test MAE": lasso_mae,
        "Test RMSE": lasso_rmse
    }
])

print(regression_comparison.round(4).to_string(index=False))


# ============================================================
# 12. LASSO ZERO-COEFFICIENT ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("LASSO FEATURE SELECTION")
print("=" * 65)

lasso_coefficients = best_lasso.named_steps["model"].coef_

coefficient_table = pd.DataFrame({
    "Feature": regression_features,
    "Coefficient": lasso_coefficients
})

print("\nLASSO COEFFICIENTS")
print(coefficient_table.to_string(index=False))

zero_features = coefficient_table.loc[
    coefficient_table["Coefficient"] == 0,
    "Feature"
].tolist()

print("\nFeatures with exactly zero coefficients:")
print(zero_features)


# ============================================================
# 13. COEFFICIENT STABILITY EXPERIMENT
# ============================================================

print("\n" + "=" * 65)
print("COEFFICIENT STABILITY EXPERIMENT")
print("=" * 65)

linear_hours_coefficients = []
ridge_hours_coefficients = []

for random_state in range(5):

    sample_X, _, sample_y, _ = train_test_split(
        X_train,
        y_train,
        train_size=0.80,
        random_state=random_state
    )

    # StandardScaler + LinearRegression.
    linear_stability = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_stability.fit(sample_X, sample_y)

    linear_coefficient = linear_stability.named_steps[
        "model"
    ].coef_[regression_features.index("hours_watched_per_week")]

    linear_hours_coefficients.append(linear_coefficient)

    # StandardScaler + Ridge(alpha=30).
    ridge_stability = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_stability.fit(sample_X, sample_y)

    ridge_coefficient = ridge_stability.named_steps[
        "model"
    ].coef_[regression_features.index("hours_watched_per_week")]

    ridge_hours_coefficients.append(ridge_coefficient)

    print(
        f"Subsample {random_state}: "
        f"Linear={linear_coefficient:.4f}, "
        f"Ridge={ridge_coefficient:.4f}"
    )

linear_coefficient_std = np.std(
    linear_hours_coefficients,
    ddof=0
)

ridge_coefficient_std = np.std(
    ridge_hours_coefficients,
    ddof=0
)

print("\nPopulation standard deviation (ddof=0)")
print(
    "Linear Regression:",
    round(linear_coefficient_std, 4)
)
print(
    "Ridge alpha=30:",
    round(ridge_coefficient_std, 4)
)


# ============================================================
# 14. REVENUE AT RISK
# ============================================================


# ============================================================
# 14. REVENUE AT RISK
# ============================================================

print("\n" + "=" * 65)
print("TASK 6: REVENUE AT RISK")
print("=" * 65)

# Rename Part B's predicted churn label to avoid confusion
# with the actual churn label in the subscriber dataset.
test_scores_clean = test_scores.rename(
    columns={"churned": "predicted_churn"}
)

# Merge the Part B test predictions with subscriber features.
priority_data = test_scores_clean.merge(
    subscribers[
        [
            "subscriber_id",
            "churned",
            "next_cycle_recharge_inr",
            *regression_features,
            "segment_name"
        ]
    ],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

priority_data = priority_data.rename(
    columns={"churned": "actual_churned"}
)

if priority_data["actual_churned"].isnull().any():
    raise ValueError(
        "Some test subscriber IDs could not be matched to clean data."
    )

# Predict next-cycle recharge for all Part B test subscribers.
priority_features = priority_data[regression_features].copy()

if priority_features.isnull().any().any():
    raise ValueError(
        "Missing test predictor values found for revenue prediction."
    )

predicted_recharge = best_ridge.predict(priority_features)

# Revenue predictions cannot be negative.
predicted_recharge = np.maximum(predicted_recharge, 0)

priority_data["predicted_next_recharge_inr"] = predicted_recharge

# Expected revenue at risk:
# Churn probability × predicted next-cycle recharge.
priority_data["revenue_at_risk_inr"] = (
    priority_data["churn_probability"]
    * priority_data["predicted_next_recharge_inr"]
)

# Select the 15 subscribers with the highest revenue at risk.
retention_priority = priority_data.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)

retention_priority = retention_priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "actual_churned"
    ]
].copy()

retention_priority_path = OUTPUT_DIR / "retention_priority.csv"

retention_priority.to_csv(
    retention_priority_path,
    index=False
)

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
print(retention_priority.round(3).to_string(index=False))

total_top15_revenue_at_risk = (
    retention_priority["revenue_at_risk_inr"].sum()
)

actual_churners_top15 = int(
    retention_priority["actual_churned"].sum()
)

print(
    "\nTotal revenue at risk in top 15: ₹",
    round(total_top15_revenue_at_risk, 2)
)

print(
    "Actual churners among top 15:",
    actual_churners_top15,
    "out of 15"
)

print("\nSaved:", retention_priority_path)


# ============================================================
# 15. FINAL OUTPUT CHECKS
# ============================================================

print("\n" + "=" * 65)
print("PART C OUTPUT VERIFICATION")
print("=" * 65)

print(
    "segments.csv rows:",
    len(pd.read_csv(segments_path))
)

print(
    "retention_priority.csv rows:",
    len(pd.read_csv(retention_priority_path))
)

print(
    "segments.csv columns:",
    pd.read_csv(segments_path).columns.tolist()
)

print(
    "retention_priority.csv columns:",
    pd.read_csv(retention_priority_path).columns.tolist()
)


# ============================================================
# 15. FINAL OUTPUT CHECKS
# ============================================================

print("\n" + "=" * 65)
print("PART C OUTPUT VERIFICATION")
print("=" * 65)

print(
    "segments.csv rows:",
    len(pd.read_csv(segments_path))
)

print(
    "retention_priority.csv rows:",
    len(pd.read_csv(retention_priority_path))
)

print(
    "segments.csv columns:",
    pd.read_csv(segments_path).columns.tolist()
)

print(
    "retention_priority.csv columns:",
    pd.read_csv(retention_priority_path).columns.tolist()
)

print("\nPART C SCRIPT COMPLETED.")
