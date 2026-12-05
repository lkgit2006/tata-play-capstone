
"""Tata Play Support Copilot: ticket classification and retention briefs."""

import sys
import json
import sqlite3
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from pydantic import BaseModel, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Add project root and src folder to imports.
ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent

for folder in (ROOT, SRC):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
import mock_llm

from llm_client import call_llm
from features import build_model_feature_row
from rag import load_policy_documents, build_vector_store, retrieve, make_context


# ============================================================
# PATHS AND CONSTANTS
# ============================================================

TICKETS_PATH = ROOT / "data" / "raw" / "tickets.csv"
EXAMPLES_PATH = ROOT / "data" / "raw" / "few_shot_examples.csv"
CLASSIFICATION_OUTPUT = ROOT / "outputs" / "ticket_classification.csv"

PRIORITY_PATH = ROOT / "outputs" / "retention_priority.csv"
SEGMENTS_PATH = ROOT / "outputs" / "segments.csv"
DATABASE_PATH = ROOT / "data" / "tataplay.db"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
BRIEFS_OUTPUT = ROOT / "outputs" / "retention_briefs.jsonl"

LABELS = ["billing", "signal", "plan_change", "cancellation"]

MODEL_FEATURES = [
    "city",
    "plan_id",
    "tenure_months",
    "age",
    "payment_mode",
    "auto_renew",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

RISK_HIGH = 0.40
RISK_MEDIUM = 0.20


# ============================================================
# TASK 2: TICKET CLASSIFICATION
# ============================================================

def prompt_to_llm(prompt_value):
    """Convert LangChain messages into API messages."""

    converted_messages = []

    for message in prompt_value.to_messages():
        role_map = {
            "system": "system",
            "human": "user",
            "ai": "assistant",
        }

        converted_messages.append({
            "role": role_map[message.type],
            "content": message.content,
        })

    return call_llm(converted_messages)


def build_classifier(system_instruction):
    """Build a ticket classification chain."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_instruction),
        ("human", "{ticket}"),
    ])

    return prompt | prompt_to_llm | StrOutputParser()


def track_rate_limits(run_function, tickets):
    """Count recovered HTTP 429 responses."""

    mock_llm.reset()

    original_post = mock_llm.post
    stats = {"rate_limits": 0}

    def tracked_post(url, headers=None, json=None, timeout=None):
        response = original_post(
            url,
            headers=headers,
            json=json,
            timeout=timeout,
        )

        if response.status_code == 429:
            stats["rate_limits"] += 1

        return response

    mock_llm.post = tracked_post

    try:
        results = [
            run_function(ticket)
            for ticket in tickets
        ]
    finally:
        mock_llm.post = original_post

    return results, stats["rate_limits"]


def run_ticket_classification():
    """Run weak, strong zero-shot and few-shot classification."""

    tickets_df = pd.read_csv(TICKETS_PATH)
    examples_df = pd.read_csv(EXAMPLES_PATH)

    readable = tickets_df[
        tickets_df["text"].fillna("").str.strip().ne("")
        & tickets_df["text"].fillna("").str.strip().ne("...")
    ].copy()

    print("\n" + "=" * 60)
    print("TASK 2: TICKET CLASSIFICATION")
    print("=" * 60)

    print("Total tickets:", len(tickets_df))
    print("Readable tickets:", len(readable))
    print("Excluded tickets:", len(tickets_df) - len(readable))

    weak_system = "TICKET CLASSIFIER. Classify the ticket."

    strong_system = """TICKET CLASSIFIER

You are an experienced customer-support ticket classification assistant.
Classify the customer's ticket into exactly one of these four labels:
billing, signal, plan_change, cancellation.

Choose the label that best represents the customer's main issue.
Respond with only the label and nothing else.
Do not create new labels or add explanations."""

    example_lines = []

    for _, example in examples_df.iterrows():
        example_lines.append(
            f"Ticket: {example['text']}\nLabel: {example['label']}"
        )

    few_shot_system = (
        strong_system
        + "\n\nHere are labelled examples:\n\n"
        + "\n\n".join(example_lines)
    )

    weak_chain = build_classifier(weak_system)
    zero_shot_chain = build_classifier(strong_system)
    few_shot_chain = build_classifier(few_shot_system)

    ticket_texts = readable["text"].tolist()

    weak_results, weak_429 = track_rate_limits(
        lambda ticket: weak_chain.invoke({"ticket": ticket}),
        ticket_texts,
    )

    zero_results, zero_429 = track_rate_limits(
        lambda ticket: zero_shot_chain.invoke({"ticket": ticket}),
        ticket_texts,
    )

    few_results, few_429 = track_rate_limits(
        lambda ticket: few_shot_chain.invoke({"ticket": ticket}),
        ticket_texts,
    )

    actual = readable["true_category"].tolist()

    def report(name, predictions, recovered):
        valid_count = sum(
            prediction in LABELS for prediction in predictions
        )

        correct_count = sum(
            prediction == truth
            for prediction, truth in zip(predictions, actual)
        )

        accuracy = correct_count / len(actual) * 100

        print(f"\n{name}")
        print(f"Valid labels: {valid_count}/{len(actual)}")
        print(f"Correct predictions: {correct_count}/{len(actual)}")
        print(f"Accuracy: {accuracy:.2f}%")
        print(f"Recovered rate limits: {recovered}")

    report("WEAK PROMPT", weak_results, weak_429)
    report("STRONG ZERO-SHOT", zero_results, zero_429)
    report("FEW-SHOT", few_results, few_429)

    output_df = pd.DataFrame({
        "ticket_id": readable["ticket_id"].values,
        "true_category": readable["true_category"].values,
        "zero_shot": zero_results,
        "few_shot": few_results,
    })

    CLASSIFICATION_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(CLASSIFICATION_OUTPUT, index=False)

    print("\nSaved:", CLASSIFICATION_OUTPUT)

    errors = output_df[
        output_df["few_shot"] != output_df["true_category"]
    ]

    print("\nFEW-SHOT MISCLASSIFICATIONS")
    print(errors.to_string(index=False))
    print("\nTASK 2 COMPLETED.")


# ============================================================
# TASK 5: RETENTION BRIEF STRUCTURE
# ============================================================

class RetentionBrief(BaseModel):
    """Validated retention recommendation returned by the model."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def get_risk_band(probability):
    """Convert a churn probability into a risk band."""

    if probability >= RISK_HIGH:
        return "High"

    if probability >= RISK_MEDIUM:
        return "Medium"

    return "Low"


def call_retention_model(user_message):
    """Call the mock/live LLM with a retention brief instruction."""

    system_message = """RETENTION BRIEF

You are a Tata Play customer-retention assistant.

Return exactly one valid JSON object and nothing else.
The JSON object must contain these four fields:
- subscriber_id
- risk_band
- recommended_action
- policy_source

Use only the facts and policy context supplied by the user.
Do not invent policy rules or policy filenames.
The policy_source must be the filename supporting the recommendation.
Follow the applicable retention policy rule.
"""

    response = call_llm(
        [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ],
        temperature=0.0,
        max_tokens=300,
    )

    return response.strip()


def validate_retention_brief(response, subscriber_id, risk_band,
                             retrieved_sources):
    """Validate JSON structure and business consistency."""

    brief = RetentionBrief.model_validate_json(response)

    if brief.subscriber_id != subscriber_id:
        raise ValueError("Returned subscriber_id does not match input.")

    if brief.risk_band != risk_band:
        raise ValueError("Returned risk_band does not match input.")

    if brief.policy_source not in retrieved_sources:
        raise ValueError(
            "The returned policy filename was not among the retrieved sources."
        )

    policy_path = ROOT / "data" / "policies" / brief.policy_source

    if not policy_path.exists():
        raise ValueError("The returned policy file does not exist.")

    return brief


def generate_validated_brief(user_message, subscriber_id, risk_band,
                             retrieved_sources, max_retries=2):
    """Generate a brief and retry if JSON or consistency validation fails."""

    messages = [
        {
            "role": "system",
            "content": """RETENTION BRIEF

You are a Tata Play customer-retention assistant.
Return exactly one valid JSON object and nothing else.
Required fields: subscriber_id, risk_band, recommended_action, policy_source.
Use only the supplied facts and policy context.
Do not invent policy rules or filenames.""",
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]

    for attempt in range(max_retries + 1):
        response = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300,
        ).strip()

        try:
            return validate_retention_brief(
                response,
                subscriber_id,
                risk_band,
                retrieved_sources,
            )

        except (ValidationError, ValueError) as error:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Could not validate brief for {subscriber_id}: {error}"
                ) from error

            # Preserve the original facts and context for the retry.
            messages.append({
                "role": "assistant",
                "content": response,
            })

            messages.append({
                "role": "user",
                "content": (
                    user_message
                    + "\n\nVALIDATION ERROR: "
                    + str(error)
                    + "\nReturn the corrected JSON object only."
                ),
            })

    raise RuntimeError("Unexpected validation retry failure.")


# ============================================================
# TASK 5: BUILD ONE RETENTION BRIEF
# ============================================================

def build_brief(subscriber_id, connection, model, priority_row,
                segment_name, collection):
    """Build and validate a retention brief for one subscriber."""

    # 1. Read subscriber information and build the exact model features.
    feature_row = build_model_feature_row(
        connection,
        subscriber_id
    )

    model_input = feature_row[MODEL_FEATURES].copy()

    # 2. Re-score using the saved Part B model.
    rescored_probability = float(
        model.predict_proba(model_input)[0, 1]
    )

    original_probability = float(
        priority_row["churn_probability"]
    )

    # Compare at four decimal places, as required.
    if round(rescored_probability, 4) != round(original_probability, 4):
        raise ValueError(
            f"Probability mismatch for {subscriber_id}: "
            f"priority file={original_probability:.6f}, "
            f"re-scored={rescored_probability:.6f}"
        )

    risk_band = get_risk_band(original_probability)

    # 3. Read tenure and failed recharge count from the database features.
    tenure_months = int(feature_row.iloc[0]["tenure_months"])
    failed_recharges = int(feature_row.iloc[0]["n_failed_6m"])

    # 4. Read the subscriber's segment.
    # The segment name is supplied by the already-joined input file.
    segment = segment_name

    # 5. Retrieve the top three policy chunks using the exact query.
    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{failed_recharges} failed recharges"
    )

    retrieved = retrieve(
        collection,
        query,
        k=3
    )

    if not retrieved:
        raise ValueError(
            f"No policy chunks retrieved for {subscriber_id}."
        )

    context = make_context(retrieved)

    retrieved_sources = list(dict.fromkeys(
        item["source"] for item in retrieved
    ))

    # 6. Build the required user prompt.
    user_message = f"""FACTS:
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure_months}
failed_recharges_6m: {failed_recharges}
segment: {segment}

POLICY CONTEXT:
{context}"""

    # 7. Generate and validate the structured brief.
    brief = generate_validated_brief(
        user_message,
        subscriber_id,
        risk_band,
        retrieved_sources,
    )

    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": original_probability,
        "rescored_probability": rescored_probability,
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": failed_recharges,
        "segment": segment,
        "retrieval_query": query,
        "retrieved_sources": retrieved_sources,
    }

    return {
        "facts": facts,
        "brief": brief.model_dump(),
    }


# ============================================================
# TASK 5: RUN FOR THE 15 PRIORITY SUBSCRIBERS
# ============================================================

def run_retention_copilot():
    """Generate retention briefs for all 15 priority subscribers."""

    import joblib

    print("\n" + "=" * 60)
    print("TASK 5: RETENTION COPILOT")
    print("=" * 60)

    # Load the Part B model.
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    # Load the Part C priority list and segments.
    priority_df = pd.read_csv(PRIORITY_PATH)
    segments_df = pd.read_csv(SEGMENTS_PATH)

    if len(priority_df) != 15:
        raise ValueError(
            f"Expected 15 priority subscribers, found {len(priority_df)}."
        )

    priority_df = priority_df.merge(
        segments_df[["subscriber_id", "segment_name"]],
        on="subscriber_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_from_segments"),
    )

    if priority_df["segment_name"].isna().any():
        raise ValueError("Some priority subscribers have no segment.")

    # Load the existing RAG documents and build the same 400/60 collection.
    documents = load_policy_documents()

    client, collection, total_chunks = build_vector_store(
        documents,
        size=400,
        overlap=60,
    )

    print("Policy chunks loaded:", total_chunks)

    # Use the Part A SQLite database.
    connection = sqlite3.connect(DATABASE_PATH)

    records = []

    try:
        for _, row in priority_df.iterrows():
            subscriber_id = str(row["subscriber_id"])

            print(f"\nProcessing {subscriber_id}...")

            record = build_brief(
                subscriber_id=subscriber_id,
                connection=connection,
                model=model,
                priority_row=row,
                segment_name=row["segment_name"],
                collection=collection,
            )

            records.append(record)

            print(
                "Probability:",
                f"{record['facts']['churn_probability']:.4f}",
                "| Risk:",
                record["facts"]["risk_band"],
                "| Segment:",
                record["facts"]["segment"],
            )

            print(
                "Recommendation:",
                record["brief"]["recommended_action"]
            )

            print(
                "Policy source:",
                record["brief"]["policy_source"]
            )

    finally:
        connection.close()

    # Save one JSON object per line.
    BRIEFS_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with BRIEFS_OUTPUT.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    # Summary.
    briefs_df = pd.DataFrame([
        record["brief"] for record in records
    ])

    print("\n" + "=" * 60)
    print("RETENTION BRIEF SUMMARY")
    print("=" * 60)

    print("Total briefs:", len(records))
    print("\nRisk band counts:")
    print(briefs_df["risk_band"].value_counts().to_string())

    print("\nRecommended action counts:")
    print(
        briefs_df["recommended_action"].value_counts().to_string()
    )

    print("\nPolicy source counts:")
    print(briefs_df["policy_source"].value_counts().to_string())

    print("\nSaved:", BRIEFS_OUTPUT)
    print("\nTASK 5 COMPLETED.")

    # Keep the in-memory client alive until retrieval is complete.
    del client


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    run_ticket_classification()
    run_retention_copilot()
