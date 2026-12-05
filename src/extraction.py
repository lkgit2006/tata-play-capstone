"""Structured ticket extraction with Pydantic validation and retries."""

import sys
import json
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import mock_llm

from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

from llm_client import call_llm


TICKETS_PATH = ROOT / "data" / "raw" / "tickets.csv"
OUTPUT_PATH = ROOT / "outputs" / "ticket_extractions.jsonl"


class TicketRecord(BaseModel):
    """Validated structured information extracted from a support ticket."""

    subscriber_id: str | None = None
    category: Literal[
        "billing", "signal", "plan_change", "cancellation", "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demonstrate_validation():
    """Demonstrate Pydantic type conversion and validation errors."""

    print("\nPYDANTIC VALIDATION DEMONSTRATIONS")

    # Demonstration 1: Pydantic converts the string "3" into integer 3.
    valid_record = TicketRecord(
        subscriber_id="TP00001",
        category="billing",
        urgency="3",
        wants_refund=False,
    )

    print("\nString urgency conversion:")
    print("Input urgency: '3'")
    print("Converted urgency:", valid_record.urgency)
    print("Converted type:", type(valid_record.urgency).__name__)

    # Demonstration 2: urgency must be between 1 and 5.
    try:
        TicketRecord(
            subscriber_id="TP00001",
            category="billing",
            urgency=9,
            wants_refund=False,
        )
    except ValidationError as error:
        print("\nInvalid urgency demonstration:")
        for item in error.errors():
            print("Field:", item["loc"])
            print("Error type:", item["type"])

    # Demonstration 3: category must be one of the allowed labels.
    try:
        TicketRecord(
            subscriber_id="TP00001",
            category="refund",
            urgency=3,
            wants_refund=True,
        )
    except ValidationError as error:
        print("\nInvalid category demonstration:")
        for item in error.errors():
            print("Field:", item["loc"])
            print("Error type:", item["type"])


def convert_messages(prompt_value):
    """Convert LangChain messages into the API message format."""

    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }

    converted = []

    for message in prompt_value.to_messages():
        converted.append({
            "role": role_map[message.type],
            "content": message.content,
        })

    return converted


def prompt_to_llm(prompt_value):
    """Send formatted LangChain messages to the LLM client."""

    messages = convert_messages(prompt_value)
    return call_llm(messages)


def classify_failure(raw_response):
    """Classify a failed first response as invalid JSON or schema failure."""

    try:
        json.loads(raw_response)
        return "valid JSON but schema failure"
    except (TypeError, json.JSONDecodeError):
        return "invalid JSON"


def track_rate_limits():
    """Count HTTP 429 responses while preserving the original mock behavior."""

    original_post = mock_llm.post
    stats = {"rate_limits": 0}

    def tracked_post(url, headers=None, json=None, timeout=None):
        """Count rate-limit responses returned by the mock."""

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
    return original_post, stats


def main():
    """Extract and validate structured information from all support tickets."""

    demonstrate_validation()

    tickets_df = pd.read_csv(TICKETS_PATH)

    print("\nTOTAL TICKETS:", len(tickets_df))

    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    system_prompt = """TICKET EXTRACTOR

You are a customer-support information extraction assistant.
Extract the subscriber ID, category, urgency and refund preference
from the customer's ticket.

Use null when the subscriber ID is not available.
Category must be one of: billing, signal, plan_change, cancellation, other.
Urgency must be an integer from 1 to 5.
wants_refund must be true or false.

Return the structured result using the required format.

{format_instructions}"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}"),
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    # Required LangChain pipeline.
    chain = prompt | prompt_to_llm | parser

    # Reset the mock before processing all 150 tickets.
    mock_llm.reset()

    original_post, stats = track_rate_limits()

    output_records = []
    first_failure_kinds = {
        "invalid JSON": 0,
        "valid JSON but schema failure": 0,
    }

    first_attempt_successes = 0
    retry_successes = 0
    manual_reviews = 0

    try:
        for index, row in tickets_df.iterrows():

            ticket_id = row["ticket_id"]
            ticket_text = str(row["text"])

            # Build the original messages. The human message contains
            # exactly the ticket text, without an extra prefix.
            prompt_value = prompt.invoke({"ticket": ticket_text})
            messages = convert_messages(prompt_value)

            try:
                # First attempt uses the required pipeline.
                record = chain.invoke({"ticket": ticket_text})

                status = "valid"
                attempts = 1
                first_attempt_successes += 1

            except OutputParserException as first_error:

                first_raw = first_error.llm_output
                failure_kind = classify_failure(first_raw)
                first_failure_kinds[failure_kind] += 1

                record = None
                status = "manual_review"
                attempts = 1

                current_raw = first_raw
                current_error = first_error

                # Retry up to two times.
                for retry_number in range(1, 3):

                    # Add the previous invalid response as assistant
                    # content, followed by the validation error.
                    messages.append({
                        "role": "assistant",
                        "content": current_raw or "",
                    })

                    messages.append({
                        "role": "user",
                        "content": (
                            "VALIDATION ERROR: "
                            + str(current_error)
                            + "\nPlease correct the response and return "
                              "only valid structured JSON."
                        ),
                    })

                    new_raw = call_llm(messages)
                    attempts = retry_number + 1

                    try:
                        record = parser.parse(new_raw)
                        status = "valid"
                        retry_successes += 1
                        break

                    except OutputParserException as retry_error:
                        current_raw = retry_error.llm_output
                        current_error = retry_error

                if record is None:
                    manual_reviews += 1

            output_records.append({
                "ticket_id": ticket_id,
                "status": status,
                "attempts": attempts,
                "record": (
                    record.model_dump()
                    if record is not None
                    else None
                ),
            })

            if (index + 1) % 25 == 0:
                print(f"Processed {index + 1}/{len(tickets_df)} tickets")

    finally:
        mock_llm.post = original_post

    # Save one JSON object per line.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for item in output_records:
            file.write(json.dumps(item) + "\n")

    print("\nTASK 3 RESULTS")
    print("Total tickets:", len(tickets_df))
    print("Valid on first attempt:", first_attempt_successes)
    print("Valid after retry:", retry_successes)
    print("Manual review:", manual_reviews)

    print("\nFIRST-ATTEMPT FAILURE TYPES")
    for kind, count in first_failure_kinds.items():
        print(f"{kind}: {count}")

    print("\nRECOVERED RATE LIMITS:", stats["rate_limits"])
    print("Saved:", OUTPUT_PATH)
    print("\nPART D TASK 3 COMPLETED.")


if __name__ == "__main__":
    main()
