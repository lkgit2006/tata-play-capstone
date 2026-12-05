# Tata Play Subscriber Retention & Support Copilot

## Overview

This project builds a Tata Play Subscriber Retention & Support Copilot using data engineering, machine learning, customer segmentation, revenue prediction, and LLM-powered support automation.

The project is organized into four parts covering data foundation, churn prediction, customer segmentation and revenue prediction, and the support copilot.

## Part A — Data Foundation

### 1. Project Overview

This project builds a data foundation for analyzing Tata Play subscriber retention and recharge behaviour.

Part A focuses on:
- Auditing the supplied raw datasets.
- Cleaning subscriber and recharge data using pandas.
- Saving cleaned CSV files.
- Creating a SQLite database.
- Writing and executing four SQL analytical queries.

### 2. Raw Data Audit

The supplied datasets were inspected for dimensions, data types, missing values, duplicate records, invalid values and inconsistent categories.

| Dataset | Raw rows | Exact duplicates | Distinct IDs |
|---|---:|---:|---:|
| Subscribers | 2,415 | 15 | 2,400 subscriber IDs |
| Recharges | 13,055 | 60 | 12,995 recharge IDs |

#### Subscriber audit findings

- 99 missing age values.
- 6 age values outside the valid range of 10–100.
- 116 missing payment modes.
- 22 distinct raw city spellings.
- 6 distinct auto-renew spellings.
- 516 missing next-cycle recharge values.

#### Recharge audit findings

- 366 non-numeric recharge amount values.
- 6 distinct raw status spellings.
- 10 recharge records referenced unknown subscriber IDs.

### 3. Data Cleaning

Cleaning was performed using pandas. Exact duplicate records were removed before further transformations.

#### Subscribers

| Cleaning operation | Result |
|---|---|
| Remove exact duplicates | 2,415 → 2,400 rows |
| Standardize city names | 22 spellings → 7 cities |
| Standardize auto_renew | Yes/yes/Y → Yes; No/no/N → No |
| Handle invalid ages | 6 out-of-range values converted to missing |
| Missing age values after cleaning | 104 |
| Missing payment modes after cleaning | 114 |

City names were trimmed, converted to lowercase for matching, and mapped to the standard names Bengaluru, Chennai, Delhi, Hyderabad, Kolkata, Mumbai and Pune.

Final city counts:

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |
| **Total** | **2,400** |

Final auto-renew counts:

- No: 1,355
- Yes: 1,045

There were 514 churned subscribers, representing approximately 21.42% of the cleaned subscriber dataset.

#### Recharges

| Cleaning operation | Result |
|---|---|
| Remove exact duplicates | 13,055 → 12,995 rows |
| Remove unknown subscriber IDs | 12,995 → 12,985 rows |
| Standardize status | 6 spellings → 3 statuses |
| Convert amount_inr to numeric | 364 invalid amounts rebuilt |
| Parse recharge_date | Converted to datetime |
| Remaining missing recharge amounts | 0 |

Invalid recharge amounts were rebuilt using the corresponding subscriber's `monthly_recharge_inr`.

Final recharge status counts:

- Success: 11,442
- Failed: 1,422
- Pending: 121

Total successful recharge revenue: **₹6,457,573**.

#### Missing Value Handling

Missing values were deliberately not imputed in Part A.

The remaining missing subscriber age and payment mode values were preserved. Missing next-cycle recharge values were also not filled.

Imputation is performed later in Part B using a preprocessing pipeline fitted only on the training dataset. This prevents data leakage from validation and test datasets.

### 4. Cleaned Output Files

The following files were generated:

```text
data/
├── clean/
│   ├── subscribers.csv
│   ├── recharges.csv
│   └── plans.csv
└── tataplay.db
```

The plans dataset was copied without modification.

### 5. SQLite Database

A SQLite database named `tataplay.db` was created using Python's `sqlite3` module.

The database contains three tables:

- `subscribers`
- `recharges`
- `plans`

The cleaned pandas DataFrames were inserted using `DataFrame.to_sql()`.

### 6. SQL Analysis

Four analytical queries were created in `sql/queries.sql` and executed against the SQLite database.

#### Q1 — Revenue by Plan

Joined subscribers, recharges and plans. Calculated total successful recharge revenue, average recharge amount and distinct subscriber count.

| Plan | Total revenue (₹) | Average recharge (₹) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

#### Q2 — Subscribers Without Successful Recharges

Used a LEFT JOIN to identify subscribers without any successful recharge.

- Subscribers without successful recharges: **76**
- Subscribers among them with zero tenure: **68**

An INNER JOIN would exclude subscribers without matching successful recharge records. The LEFT JOIN preserves them, allowing their identification.

#### Q3 — Window Functions

Calculated each subscriber's total successful recharge amount and ranked subscribers within their city using:

- `RANK()`
- `DENSE_RANK()`
- `ROW_NUMBER()`

Number of subscribers with `RANK() = 1`:

| City | Count |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

Kolkata's first four ranking results:

| Subscriber | Total spend (₹) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

`RANK()` is appropriate for identifying all subscribers tied for the top spending position in a city. `ROW_NUMBER()` selects only one row, while `DENSE_RANK()` also includes the next spending tier as rank 2.

#### Q4 — Running Recharge Total

Calculated the cumulative successful recharge amount for subscriber `TP00010`, ordered by recharge date and recharge ID.

| Recharge date | Amount (₹) | Running total (₹) |
|---|---:|---:|
| 2025-10-15 | 498 | 498 |
| 2025-12-15 | 498 | 996 |
| 2026-01-15 | 498 | 1,494 |
| 2026-02-15 | 498 | 1,992 |
| 2026-03-13 | 498 | 2,490 |

Final running total: **₹2,490**.

### 7. Part A Summary

Part A established the cleaned datasets and SQLite database required for subsequent analysis.

Completed:
- Raw data audit.
- Subscriber cleaning.
- Recharge cleaning.
- Cleaned CSV generation.
- SQLite database creation.
- Four SQL analytical queries.
- Verification of query outputs against expected results.

---

# Part B — Churn Prediction

## 1. Objective

Built a machine learning pipeline to predict subscriber churn and prioritize retention actions.

Target variable: `churned`

The cleaned dataset contains 2,400 subscribers, of which 514 are churners (21.42%).

## 2. Feature Engineering

Created recharge behaviour features using recharge records from October 1, 2025, to March 31, 2026:

- `n_success_6m`: Successful recharge count.
- `n_failed_6m`: Failed recharge count.
- `recency_days`: Days since the last successful recharge.

The final model uses 12 numerical and 4 categorical features.

The following columns were excluded to prevent target leakage:

- `closure_request_logged`
- `next_cycle_recharge_inr`

## 3. Data Splitting and Preprocessing

Used stratified splitting with `random_state=42`.

| Dataset | Rows | Churners |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

Preprocessing:
- Numerical features: median imputation and StandardScaler.
- Categorical features: most-frequent imputation and OneHotEncoder.
- Preprocessing was fitted only on training data.
- Preprocessing was included inside model pipelines during cross-validation.

The test set was not used for model selection or threshold tuning.

## 4. Model Selection

Compared Logistic Regression, Decision Tree and Random Forest models.

Used GridSearchCV with 5-fold StratifiedKFold cross-validation and F1 scoring.

The selected final model was Random Forest.

The classification threshold was selected using validation data based on business costs:

- Missed churner: ₹1,200.
- Unnecessary retention offer: ₹300.

Selected threshold: **0.30**

## 5. Final Test Results

| Metric | Result |
|---|---:|
| Accuracy | 0.800 |
| Precision | 0.525 |
| Recall | 0.718 |
| F1-score | 0.607 |
| Business cost | ₹54,900 |

Confusion matrix:

| | Predicted Stay | Predicted Churn |
|---|---:|---:|
| Actual Stay | 310 | 67 |
| Actual Churn | 29 | 74 |

Business cost comparisons:

- No-action strategy: ₹123,600.
- Offer everyone: ₹113,100.
- Selected model: ₹54,900.

The final model satisfies the assignment's cost, recall and F1 requirements.

Saved model: `models/churn_model.joblib`

Test predictions: `outputs/test_scores.csv`

---

# Part C — Customer Segmentation and Revenue Prediction

## 1. Customer Segmentation

Applied K-Means clustering to identify four business-facing subscriber segments.

Evaluated cluster counts from K=2 to K=8 using inertia and silhouette scores.

Although K=2 produced the highest silhouette score, K=4 was selected to provide four interpretable business segments.

| Segment | Subscribers | Average Tenure | Average Monthly Recharge (₹) | Churn Rate |
|---|---:|---:|---:|---:|
| Value | 593 | 23.58 | 301.33 | 22.4% |
| Loyal | 543 | 34.16 | 559.73 | 13.4% |
| Premium | 480 | 34.20 | 942.32 | 10.6% |
| At-Risk | 784 | 6.32 | 513.51 | 32.8% |

Key findings:
- At-Risk subscribers have the highest churn rate.
- Premium subscribers have the highest average monthly recharge.
- Loyal subscribers have a comparatively low churn rate.

Saved output: `outputs/segments.csv`

## 2. New Subscriber Assignment

Compared manual Euclidean distances to the four cluster centroids with the K-Means prediction.

The nearest-centroid calculation and model prediction matched for the test sample.

## 3. Correlation Analysis

Identified strong correlations among viewing behaviour features.

| Feature Pair | Correlation |
|---|---:|
| Hours watched and HD hours | 0.979 |
| Hours watched and sports hours | 0.947 |
| Hours watched and channels watched | 0.938 |
| HD hours and sports hours | 0.927 |
| HD hours and channels watched | 0.921 |

These correlated variables may introduce multicollinearity in regression models.

## 4. Revenue Prediction

Trained Linear Regression, Ridge Regression and Lasso Regression models to predict next-cycle recharge amounts for non-churned subscribers.

| Model | Test R² | MAE | RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.993 | 20.16 | 24.70 |
| Ridge Regression | 0.993 | 20.16 | 24.70 |
| Lasso Regression | 0.993 | 20.11 | 24.65 |

Ridge and Lasso regularization were evaluated using cross-validation.

Lasso reduced some feature coefficients to zero, demonstrating feature selection.

A coefficient stability experiment showed lower variation for Ridge than Linear Regression in the tested subsamples.

## 5. Retention Priority

Combined churn probabilities and predicted next-cycle recharge amounts to calculate revenue at risk.

Selected the top 15 subscribers for retention prioritization.

- Top 15 estimated revenue at risk: **₹8,716.53**
- Actual churners among the selected 15: **12**

Saved output: `outputs/retention_priority.csv`

The priority list is based on the assignment's test-set data and is illustrative rather than a prospective business evaluation.

---

# Part D — Support Copilot

## 1. Reliable LLM Client

Implemented an LLM client supporting mock and optional live modes.

Features:
- HTTP status handling.
- Retry handling for HTTP 429 rate limits.
- Exponential backoff.
- Clear errors for non-retryable responses.
- Warning when output reaches the token limit.
- API key loaded from an environment variable in live mode.

The mock mode was used for project demonstrations and evaluation.

## 2. Ticket Classification

Implemented ticket classification using LangChain prompt templates and a four-category classification scheme.

Compared three prompts:

| Approach | Valid Labels | Correct Predictions | Accuracy |
|---|---:|---:|---:|
| Weak prompt | 0/146 | 0/146 | 0% |
| Strong zero-shot | 146/146 | 123/146 | 84.25% |
| Few-shot | 146/146 | 142/146 | 97.26% |

Few-shot prompting produced the best classification accuracy.

Four remaining misclassifications involved ambiguous or multiple customer intents.

Saved output: `outputs/ticket_classification.csv`

## 3. Structured Extraction

Used Pydantic to validate structured ticket extraction.

Extracted fields:
- Subscriber ID.
- Ticket category.
- Urgency.
- Refund request indicator.

Implemented parser validation and retry handling when the model returned invalid JSON or schema-incompatible values.

| Result | Count |
|---|---:|
| Total tickets | 150 |
| Valid on first attempt | 118 |
| Recovered after retry | 28 |
| Sent for manual review | 4 |
| Final valid records | 146 |

Saved output: `outputs/ticket_extractions.jsonl`

## 4. Retrieval-Augmented Generation

Created a policy knowledge base using five policy documents.

Implemented:
- Text chunking with 400-character chunks and 60-character overlap.
- Chroma vector storage.
- Cosine similarity retrieval.
- Top-3 policy retrieval.
- Context-grounded answering.
- Explicit fallback for unanswerable questions.

Evaluation:

| Evaluation | Result |
|---|---:|
| Answerable questions | 12 |
| Expected facts retrieved in top 3 | 12/12 |
| Grounded answers containing expected facts | 12/12 |
| Unanswerable questions correctly rejected | 4/4 |
| Keyword baseline top-1 accuracy | 9/12 |

Compared chunk sizes of 400/60 and 200/30. The 400/60 configuration performed better on the evaluation set.

The system uses an explicit fallback:

`I don't have enough information to answer that.`

Saved output: `outputs/rag_eval.csv`

## 5. Retention Copilot

Implemented a retention brief generator for the 15 subscribers in the retention priority list.

For each subscriber, the Copilot:
1. Retrieves subscriber and recharge information from SQLite.
2. Rebuilds the model feature row using shared feature engineering.
3. Scores the subscriber with the saved churn model.
4. Checks the score against the probability in the retention priority file to four decimal places.
5. Assigns a High, Medium or Low risk band.
6. Retrieves the subscriber's segment.
7. Retrieves the top three relevant policy chunks.
8. Generates a structured retention brief.
9. Validates the brief using Pydantic and retries invalid responses.

Risk bands:
- High: probability ≥ 0.40.
- Medium: probability ≥ 0.20 and below 0.40.
- Low: probability below 0.20.

Results for the 15 subscribers:

| Result | Count |
|---|---:|
| Total briefs | 15 |
| High risk | 14 |
| Medium risk | 1 |
| Low risk | 0 |

Recommended actions:

| Action | Count |
|---|---:|
| Auto-renew setup call and grace extension | 4 |
| 15% loyalty discount | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer | 1 |

All 15 briefs passed validation and cited `retention_offers_policy.txt`.

Saved output: `outputs/retention_briefs.jsonl`

---

# Project Structure

```text
tata-play-capstone/
├── data/
│   ├── raw/
│   ├── clean/
│   ├── processed/
│   ├── policies/
│   └── tataplay.db
├── models/
│   └── churn_model.joblib
├── notebooks/
├── outputs/
│   ├── test_scores.csv
│   ├── segments.csv
│   ├── retention_priority.csv
│   ├── ticket_classification.csv
│   ├── ticket_extractions.jsonl
│   ├── rag_eval.csv
│   └── retention_briefs.jsonl
├── reports/
├── sql/
│   └── queries.sql
├── src/
│   ├── features.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── segmentation.py
│   ├── copilot.py
│   ├── extraction.py
│   └── rag.py
├── generate_data.py
├── mock_llm.py
├── requirements.txt
└── README.md
```

## Reproduce

## Requirements

- Python 3.12
- Git
- Required packages listed in `requirements.txt`

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Execution Order

Run the supplied data generator:

```powershell
python generate_data.py
```

Run the data cleaning and database preparation scripts, followed by feature engineering and model training:

```powershell
python src/data_processing.py
python src/feature_engineering.py
python src/train_model.py
```

Run segmentation and revenue prediction:

```powershell
python src/segmentation.py
```

Run the support copilot and structured extraction:

```powershell
python src/extraction.py
python src/rag.py
python src/copilot.py
```

The exact scripts should be run from the repository root. The mock LLM is used for demonstrations; live API access is optional and requires an appropriately configured environment variable.

# Limitations and Next Steps

## Limitations

1. **Synthetic data:** The project uses generated subscriber, recharge and ticket records. Real customer behaviour may differ.
2. **Historical observation window:** Recharge behaviour is based on a fixed observation window ending March 31, 2026. Model performance may change as customer behaviour changes.
3. **Mock LLM evaluation:** LLM demonstrations use a deterministic mock service. Results do not establish the performance of a live production LLM.
4. **Test-set-based retention shortlist:** The top-15 priority list uses the assignment's test-set records, so it is illustrative and not a prospective deployment evaluation.
5. **Limited policy knowledge base:** RAG evaluation uses five policy documents and a small set of 16 evaluation questions.
6. **Model generalization:** Churn predictions and segmentation results require evaluation on future real-world data before operational use.
7. **Retrieval threshold:** Similarity scores for some answerable and unanswerable questions are relatively close, so retrieval confidence needs further calibration.

