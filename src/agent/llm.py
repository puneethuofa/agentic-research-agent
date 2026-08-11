"""
Thin wrapper around the Anthropic API.

Kept in one place so every node calls the model the same way, and so tests
can monkeypatch `call_llm` / `call_llm_json` without touching node logic.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

DEFAULT_MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-4-6")


def _client():
    # Imported lazily so importing this module doesn't require the
    # `anthropic` package / API key to be present at test-collection time.
    import anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or `export ANTHROPIC_API_KEY=sk-...`."
        )
    return anthropic.Anthropic(api_key=api_key)


def call_llm(system: str, user: str, max_tokens: int = 1500, model: str = DEFAULT_MODEL) -> str:
    """Single-turn completion. Returns raw text."""
    client = _client()
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


def call_llm_json(system: str, user: str, max_tokens: int = 1500, model: str = DEFAULT_MODEL) -> Any:
    """
    Call the LLM with an instruction to return ONLY JSON, then parse it.
    Strips markdown code fences defensively, since models sometimes add
    them even when told not to.
    """
    json_system = (
        f"{system}\n\n"
        "Respond with ONLY valid JSON. No markdown fences, no preamble, no commentary."
    )
    raw = call_llm(json_system, user, max_tokens=max_tokens, model=model)
    cleaned = re.sub(r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM did not return valid JSON: {e}\nRaw output:\n{raw}") from e
