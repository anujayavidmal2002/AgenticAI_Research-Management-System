"""Thin wrappers around the Google Gemini SDK (google-genai).

The graph nodes only depend on the small interface these classes expose
(`complete_text`, `complete_json`, `embed`), which keeps the agents easy to test
with fakes and keeps the provider swappable.
"""

import json
import time
from collections.abc import Callable
from typing import TypeVar

from google import genai
from google.genai import errors, types

T = TypeVar("T")
RETRYABLE_CODES = {429, 500, 503}


def _with_retry(call: Callable[[], T], attempts: int = 5) -> T:
    """Retry transient Gemini errors (rate limits, overload) with exponential backoff."""
    for attempt in range(attempts):
        try:
            return call()
        except errors.APIError as exc:
            if exc.code not in RETRYABLE_CODES or attempt == attempts - 1:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


class GeminiLLM:
    def __init__(self, api_key: str, model: str):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def complete_text(self, system: str, user: str) -> str:
        resp = _with_retry(
            lambda: self.client.models.generate_content(
                model=self.model,
                contents=user,
                config=types.GenerateContentConfig(system_instruction=system, temperature=0.2),
            )
        )
        return resp.text or ""

    def complete_json(self, system: str, user: str) -> dict:
        resp = _with_retry(
            lambda: self.client.models.generate_content(
                model=self.model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=0,
                    response_mime_type="application/json",
                ),
            )
        )
        try:
            return json.loads(resp.text or "{}")
        except json.JSONDecodeError:
            return {}


class GeminiEmbedder:
    def __init__(self, api_key: str, model: str, dim: int):
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = _with_retry(
            lambda: self.client.models.embed_content(
                model=self.model,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=self.dim,
                ),
            )
        )
        return [list(e.values) for e in resp.embeddings]
