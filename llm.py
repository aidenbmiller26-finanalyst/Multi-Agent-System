"""Shared Anthropic client.

One client instance is reused across all agents. The SDK reads credentials from
the environment (ANTHROPIC_API_KEY) — we never pass a key explicitly.
"""
from __future__ import annotations

import anthropic

_client: anthropic.Anthropic | None = None


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client
