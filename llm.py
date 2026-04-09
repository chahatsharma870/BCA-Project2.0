"""
modules/llm.py
--------------
Ollama interaction layer for NexusAI.

Supports:
  - Standard (blocking) chat
  - Streaming chat (renders token-by-token in Streamlit)
  - Model listing with graceful fallback
  - Rich error messages that guide the user to fix issues
"""

from __future__ import annotations

import importlib
from typing import Generator

import streamlit as st

from config import AppConfig

# Optional import — app still loads even if the package is missing
_ollama = None
try:
    _ollama = importlib.import_module("ollama")
except ModuleNotFoundError:
    pass


class OllamaClient:
    """Thin wrapper around the Ollama Python SDK."""

    # ── Status ────────────────────────────────────────────────────

    def is_running(self) -> bool:
        """Return True if the Ollama server is reachable."""
        if _ollama is None:
            return False
        try:
            _ollama.list()
            return True
        except Exception:
            return False

    def available_models(self) -> list[str]:
        """
        Query running Ollama instance for pulled models.
        Falls back to a sensible default list on any error.
        """
        if _ollama is None:
            return AppConfig.FALLBACK_MODELS
        try:
            result = _ollama.list()
            # SDK may return a dict or an object depending on version
            models: list = (
                result.get("models", [])
                if isinstance(result, dict)
                else getattr(result, "models", [])
            )
            names: list[str] = []
            for m in models:
                name = (
                    m.get("name")
                    if isinstance(m, dict)
                    else getattr(m, "model", None) or getattr(m, "name", None)
                )
                if name:
                    names.append(name)
            return names or AppConfig.FALLBACK_MODELS
        except Exception:
            return AppConfig.FALLBACK_MODELS

    # ── Chat (blocking) ───────────────────────────────────────────

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        system: str = "",
    ) -> str:
        """
        Send messages to Ollama and return the full reply string.

        Args:
            model:    Model name (e.g. "phi3").
            messages: List of {"role": …, "content": …} dicts.
            system:   Optional system prompt prepended to the conversation.

        Returns:
            The assistant's reply, or a formatted error string.
        """
        if _ollama is None:
            return self._err_no_client()

        full_messages = self._build_messages(messages, system)

        try:
            response = _ollama.chat(
                model=model,
                messages=full_messages,
                options={"num_ctx": 4096},
            )
            # Handle both dict and object responses
            if isinstance(response, dict):
                return response["message"]["content"]
            return response.message.content  # type: ignore[union-attr]

        except Exception as exc:
            return self._fmt_error(exc)

    # ── Chat (streaming) ──────────────────────────────────────────

    def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        system: str = "",
    ) -> str:
        """
        Stream tokens from Ollama and render them live in a Streamlit
        `st.write_stream` container.

        Returns the complete assembled reply string for persistence.
        """
        if _ollama is None:
            error = self._err_no_client()
            st.error(error)
            return error

        full_messages = self._build_messages(messages, system)

        try:
            stream: Generator = _ollama.chat(
                model=model,
                messages=full_messages,
                stream=True,
                options={"num_ctx": 4096},
            )

            def _token_gen():
                for chunk in stream:
                    if isinstance(chunk, dict):
                        yield chunk.get("message", {}).get("content", "")
                    else:
                        yield getattr(chunk.message, "content", "")

            reply = st.write_stream(_token_gen())
            return reply or ""

        except Exception as exc:
            error = self._fmt_error(exc)
            st.error(error)
            return error

    # ── Private helpers ───────────────────────────────────────────

    @staticmethod
    def _build_messages(
        messages: list[dict[str, str]],
        system: str,
    ) -> list[dict[str, str]]:
        """Prepend system prompt when provided."""
        if system:
            return [{"role": "system", "content": system}] + messages
        return messages

    @staticmethod
    def _err_no_client() -> str:
        return (
            "❌ **Ollama Python client not installed.**\n\n"
            "Fix it in your terminal:\n"
            "```bash\npip install ollama\n```"
        )

    @staticmethod
    def _fmt_error(exc: Exception) -> str:
        msg = str(exc).lower()
        if "connection" in msg or "refused" in msg or "connect" in msg:
            return (
                "❌ **Ollama is not running.**\n\n"
                "Start it with:\n"
                "```bash\nollama serve\n```\n"
                "Then pull a model if you haven't already:\n"
                "```bash\nollama pull phi3\n```"
            )
        if "model" in msg and ("not found" in msg or "pull" in msg):
            return (
                "❌ **Model not found.**\n\n"
                "Pull it first:\n"
                "```bash\nollama pull phi3\n```"
            )
        return f"❌ **Ollama error:** {exc}"
