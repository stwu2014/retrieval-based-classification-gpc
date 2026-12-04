"""OpenAI Responses API client for hard-negative labeling (GPT-6 family).

GPT-6 models are all reasoning models, which OpenAI recommends calling through the
Responses API rather than Chat Completions.

One call labels one group of rows. The static prompt (instructions + taxonomy tree) is
the first input message and the rows the last, so every call shares the same prefix and
OpenAI's automatic prompt caching can reuse it. The static prompt is deliberately not
sent as top-level ``instructions``: on GPT-6.2 models those are appended after the input
and billed uncached on every call.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..env import ENV_FILE, get_secret
from .prompt import OUTPUT_SCHEMA

API_KEY_VAR = "OPENAI_API_KEY"

TEXT_FORMAT = {
    "format": {"type": "json_schema", "name": "hard_negatives", "schema": OUTPUT_SCHEMA, "strict": True}
}


@dataclass
class LabelResult:
    """Outcome of one call. ``payload`` is set only when ``failure`` is None."""

    payload: dict | None
    failure: str | None
    usage: dict = field(default_factory=dict)
    finish_reason: str | None = None
    text: str | None = None


def openai_api_key(env_file: str | Path = ENV_FILE) -> str:
    """OPENAI_API_KEY from the environment, else from the project's .env."""
    key = get_secret(API_KEY_VAR, env_file)
    if not key:
        raise RuntimeError(f"{API_KEY_VAR} not set; add it to {env_file} or export it")
    return key


class OpenAINegativesClient:
    def __init__(
        self,
        model: str,
        max_output_tokens: int,
        reasoning_effort: str | None = None,
        prompt_cache_key: str | None = None,
        store: bool = False,
        max_retries: int = 5,
        api_key: str | None = None,
        client=None,  # injectable for tests; defaults to openai.OpenAI()
        text_format: dict = TEXT_FORMAT,  # structured-output schema; other jobs pass their own
    ):
        if client is None:
            import openai

            # The SDK retries 429s, 5xx and connection errors.
            client = openai.OpenAI(api_key=api_key or openai_api_key(), max_retries=max_retries)
        self.client = client
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort
        self.prompt_cache_key = prompt_cache_key
        self.store = store
        self.text_format = text_format

    def request_kwargs(self, system_prompt: str, user_message: str) -> dict:
        kwargs = {
            "model": self.model,
            "input": [
                {"role": "developer", "content": system_prompt},  # static, cached prefix
                {"role": "user", "content": user_message},  # the rows, last
            ],
            "text": self.text_format,
            # Caps reasoning + visible output together.
            "max_output_tokens": self.max_output_tokens,
            # True keeps the response on OpenAI's side, so it shows in the platform logs.
            "store": self.store,
        }
        if self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        if self.prompt_cache_key:
            kwargs["prompt_cache_key"] = self.prompt_cache_key
        return kwargs

    def label(self, system_prompt: str, user_message: str) -> LabelResult:
        import openai

        try:
            response = self.client.responses.create(**self.request_kwargs(system_prompt, user_message))
        except openai.BadRequestError as e:  # not retryable: the request itself is wrong
            return LabelResult(None, f"bad_request: {e.message}")
        except openai.APIError as e:  # retries exhausted, or other API failure
            return LabelResult(None, f"api_error: {type(e).__name__}")
        return parse_response(response)


def parse_response(response) -> LabelResult:
    usage = usage_dict(getattr(response, "usage", None))
    status = getattr(response, "status", None)
    text = getattr(response, "output_text", None) or None
    result = LabelResult(None, None, usage, status, text)

    if status == "incomplete":
        details = getattr(response, "incomplete_details", None)
        reason = getattr(details, "reason", None) or "unknown"
        result.failure = "max_tokens" if reason == "max_output_tokens" else f"incomplete_{reason}"
    elif has_refusal(response):
        result.failure = "refusal"
    elif not text:
        result.failure = "no_text"
    else:
        try:
            result.payload = json.loads(text)
        except json.JSONDecodeError:
            result.failure = "bad_json"
    return result


def has_refusal(response) -> bool:
    """A refusal is a ``refusal`` content part inside a ``message`` output item."""
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) != "message":
            continue
        if any(getattr(part, "type", None) == "refusal" for part in getattr(item, "content", None) or []):
            return True
    return False


def usage_dict(usage) -> dict:
    if usage is None:
        return {}
    inp = getattr(usage, "input_tokens_details", None)
    out = getattr(usage, "output_tokens_details", None)
    return {
        "input_tokens": usage.input_tokens or 0,
        "output_tokens": usage.output_tokens or 0,
        "cached_tokens": getattr(inp, "cached_tokens", 0) or 0,
        "cache_write_tokens": getattr(inp, "cache_write_tokens", 0) or 0,
        "reasoning_tokens": getattr(out, "reasoning_tokens", 0) or 0,
    }
