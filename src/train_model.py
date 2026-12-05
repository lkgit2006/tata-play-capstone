
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

data = pd.read_csv(
    ROOT / "data" / "processed" / "model_data.csv"
)

TARGET = "churned"
LEAKAGE_COLUMNS = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

X = data.drop(
    columns=[TARGET] + LEAKAGE_COLUMNS + ["subscriber_id"]
)
y = data[TARGET]

# --------------------------------------------------
# 2. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

X_remaining, X_test, y_remaining, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_remaining,
    y_remaining,
    test_size=0.25,
    stratify=y_remaining,
    random_state=42
)

test_ids = data.loc[X_test.index, "subscriber_id"]

print("Training set:", X_train.shape, "Churners:", int(y_train.sum()))
print("Validation set:", X_val.shape, "Churners:", int(y_val.sum()))
print("Test set:", X_test.shape, "Churners:", int(y_test.sum()))

# --------------------------------------------------
# 3. FEATURE TYPES
# --------------------------------------------------

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

print("\nNumerical features:", len(numeric_features))
print(numeric_features)

print("\nCategorical features:", len(categorical_features))
print(categorical_features)

# --------------------------------------------------
# 4. PREPROCESSOR
# --------------------------------------------------

def make_preprocessor():

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

# --------------------------------------------------
# 5. BASELINE LOGISTIC REGRESSION
# --------------------------------------------------

baseline_pipeline = Pipeline(steps=[
    ("preprocessor", make_preprocessor()),
    ("classifier", LogisticRegression(max_iter=1000))
])

baseline_pipeline.fit(X_train, y_train)

baseline_pred = baseline_pipeline.predict(X_val)

print("\nLogistic Regression Baseline")
print("Accuracy:", round(accuracy_score(y_val, baseline_pred), 3))
print("Precision:", round(precision_score(y_val, baseline_pred), 3))
print("Recall:", round(recall_score(y_val, baseline_pred), 3))
print("F1:", round(f1_score(y_val, baseline_pred), 3))

# --------------------------------------------------
# 6. DECISION TREE
# --------------------------------------------------

tree_pipeline = Pipeline(steps=[
    ("preprocessor", make_preprocessor()),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

tree_pipeline.fit(X_train, y_train)

tree_pred = tree_pipeline.predict(X_val)

print("\nDecision Tree Baseline")
print("Accuracy:", round(accuracy_score(y_val, tree_pred), 3))
print("Precision:", round(precision_score(y_val, tree_pred), 3))
print("Recall:", round(recall_score(y_val, tree_pred), 3))
print("F1:", round(f1_score(y_val, tree_pred), 3))

# --------------------------------------------------
# 7. DECISION TREE DEPTH COMPARISON
# --------------------------------------------------

print("\nDecision Tree Depth Comparison")

for depth in range(1, 11):

    model = Pipeline(steps=[
        ("preprocessor", make_preprocessor()),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    print(
        f"Depth: {depth:2d} | "
        f"Train F1: {f1_score(y_train, train_pred):.3f} | "
        f"Validation F1: {f1_score(y_val, val_pred):.3f}"
    )

# --------------------------------------------------
# 8. RANDOM FOREST BASELINE
# --------------------------------------------------

rf_baseline = Pipeline(steps=[
    ("preprocessor", make_preprocessor()),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

rf_baseline.fit(X_train, y_train)

rf_baseline_pred = rf_baseline.predict(X_val)

print("\nRandom Forest Baseline")
print("Accuracy:", round(accuracy_score(y_val, rf_baseline_pred), 3))
print("Precision:", round(precision_score(y_val, rf_baseline_pred), 3))
print("Recall:", round(recall_score(y_val, rf_baseline_pred), 3))
print("F1:", round(f1_score(y_val, rf_baseline_pred), 3))

# --------------------------------------------------
# 9. CROSS-VALIDATION
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\n5-fold cross-validation configured!")

# --------------------------------------------------
# 10. LOGISTIC REGRESSION GRID SEARCH
# --------------------------------------------------

print("\nTuning Logistic Regression...")

logistic_pipeline = Pipeline(steps=[
    ("preprocessor", make_preprocessor()),
    ("classifier", LogisticRegression(max_iter=1000))
])

logistic_grid = GridSearchCV(
    logistic_pipeline,
    param_grid={
        "classifier__C": [0.01, 0.1, 1, 10, 100]
    },
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

logistic_grid.fit(X_train, y_train)

print("Best Logistic Parameters:", logistic_grid.best_params_)
print("Best Logistic CV F1:", round(logistic_grid.best_score_, 3))

# --------------------------------------------------
# 11. RANDOM FOREST GRID SEARCH
# --------------------------------------------------

print("\nTuning Random Forest...")

rf_pipeline = Pipeline(steps=[
    ("preprocessor", make_preprocessor()),
    ("classifier", RandomForestClassifier(
        random_state=42,
        n_jobs=1
    ))
])

rf_grid = GridSearchCV(
    rf_pipeline,
    param_grid={
        "classifier__n_estimators": [50, 100, 150],
        "classifier__max_depth": [3, 4, 5, 6, 8],
        "classifier__max_features": [3, 4, 5]
    },
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)

print("Best Random Forest Parameters:", rf_grid.best_params_)
print("Best Random Forest CV F1:", round(rf_grid.best_score_, 3))

# --------------------------------------------------
# 12. VALIDATION MODEL COMPARISON
# --------------------------------------------------

best_logistic = logistic_grid.best_estimator_
best_rf = rf_grid.best_estimator_

logistic_val_prob = best_logistic.predict_proba(X_val)[:, 1]
rf_val_prob = best_rf.predict_proba(X_val)[:, 1]

print("\nTuned Model Validation F1")
print("Logistic:", round(f1_score(
    y_val, (logistic_val_prob >= 0.5).astype(int)
), 3))
print("Random Forest:", round(f1_score(
    y_val, (rf_val_prob >= 0.5).astype(int)
), 3))

# --------------------------------------------------
# 13. BUSINESS COST THRESHOLD TUNING
# --------------------------------------------------

def calculate_business_cost(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = (fn * 1200) + (fp * 300)

    return {
        "threshold": threshold,
        "cost": cost,
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(y_true, predictions),
        "f1": f1_score(y_true, predictions),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


thresholds = np.arange(0.10, 0.91, 0.05)

results = []

for model_name, probabilities in [
    ("Logistic Regression", logistic_val_prob),
    ("Random Forest", rf_val_prob)
]:

    for threshold in thresholds:

        result = calculate_business_cost(
            y_val,
            probabilities,
            threshold
        )

        result["model"] = model_name
        results.append(result)

        print(
            f"{model_name} | "
            f"Threshold: {threshold:.2f} | "
            f"Cost: ₹{result['cost']} | "
            f"Recall: {result['recall']:.3f} | "
            f"F1: {result['f1']:.3f}"
        )

# Select the model and threshold with the lowest
# validation cost among candidates meeting recall/F1 targets.

eligible_results = [
    r for r in results
    if r["recall"] >= 0.55 and r["f1"] >= 0.50
]

if not eligible_results:
    raise RuntimeError(
        "No validation candidate meets recall and F1 requirements."
    )

selected = min(eligible_results, key=lambda r: r["cost"])

if selected["model"] == "Random Forest":
    final_model = best_rf
else:
    final_model = best_logistic

selected_threshold = selected["threshold"]

print("\nFINAL MODEL SELECTED USING VALIDATION DATA")
print("Model:", selected["model"])
print("Threshold:", selected_threshold)
print("Validation cost:", selected["cost"])
print("Validation recall:", round(selected["recall"], 3))
print("Validation F1:", round(selected["f1"], 3))

# --------------------------------------------------
# 14. FINAL TEST EVALUATION
# --------------------------------------------------

# The test set is used only now, after model and
# threshold selection have been completed.

test_probabilities = final_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= selected_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()

test_accuracy = accuracy_score(y_test, test_predictions)
test_precision = precision_score(
    y_test, test_predictions, zero_division=0
)
test_recall = recall_score(y_test, test_predictions)
test_f1 = f1_score(y_test, test_predictions)

test_cost = (fn * 1200) + (fp * 300)

no_action_cost = int(y_test.sum()) * 1200
everyone_cost = (len(y_test) - int(y_test.sum())) * 300

print("\nFINAL TEST RESULTS")
print("------------------")
print("Accuracy:", round(test_accuracy, 3))
print("Precision:", round(test_precision, 3))
print("Recall:", round(test_recall, 3))
print("F1:", round(test_f1, 3))
print("Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions))
print("Test Business Cost: ₹", test_cost)
print("No-action Cost: ₹", no_action_cost)
print("Everyone-offered Cost: ₹", everyone_cost)

print("\nASSIGNMENT REQUIREMENT CHECK")
print("Cost <= ₹74,160:", test_cost <= 74160)
print("Recall >= 0.55:", test_recall >= 0.55)
print("F1 >= 0.50:", test_f1 >= 0.50)

# --------------------------------------------------
# 15. SAVE FINAL MODEL
# --------------------------------------------------

models_dir = ROOT / "models"
models_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(
    final_model,
    models_dir / "churn_model.joblib"
)

print("\nSaved model:", models_dir / "churn_model.joblib")

# --------------------------------------------------
# 16. SAVE TEST SCORES
# --------------------------------------------------

outputs_dir = ROOT / "outputs"
outputs_dir.mkdir(parents=True, exist_ok=True)

test_scores = pd.DataFrame({
    "subscriber_id": test_ids.values,
    "churn_probability": test_probabilities,
    "churned": test_predictions
})

test_scores.to_csv(
    outputs_dir / "test_scores.csv",
    index=False
)

print("Saved test scores:", outputs_dir / "test_scores.csv")
print("\nPart B training and evaluation completed.")
