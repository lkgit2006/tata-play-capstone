
"""Reliable chat-completion client for the offline mock and optional live mode."""

import os
import time
import warnings

import requests
import mock_llm


BASE_DELAY = 0.05
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send a chat request, retry rate limits, and return the assistant text."""
    live_mode = os.getenv("LLM_MODE", "mock").lower() == "live"

    if live_mode:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Live mode requires the OPENROUTER_API_KEY environment variable."
            )
        url = LIVE_URL
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        post_request = requests.post
    else:
        # The offline mock accepts any non-empty Bearer token.
        url = mock_llm.URL
        headers = {
            "Authorization": "Bearer offline-mock-token",
            "Content-Type": "application/json",
        }
        post_request = mock_llm.post

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for retry_number in range(4):
        if retry_number > 0:
            time.sleep(BASE_DELAY * (2 ** (retry_number - 1)))

        response = post_request(
            url,
            headers=headers,
            json=payload,
            timeout=30,
        )

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                warnings.warn(
                    "The response reached the max_tokens limit and may be incomplete.",
                    RuntimeWarning,
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if retry_number < 3:
                continue
            raise RuntimeError(
                "Chat API rate limit (429) remained after 3 retries."
            )

        error_message = response.text
        raise RuntimeError(
            f"Chat API request failed with status "
            f"{response.status_code}: {error_message}"
        )

    raise RuntimeError("Chat API request failed unexpectedly.")
