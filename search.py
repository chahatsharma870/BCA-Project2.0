"""
modules/search.py
-----------------
DuckDuckGo web search integration for NexusAI.
No API key required. Free and privacy-respecting.
"""

from __future__ import annotations

import requests


class WebSearch:
    """Static helper for DuckDuckGo Instant Answer API queries."""

    DDG_URL = "https://api.duckduckgo.com/"
    TIMEOUT = 8  # seconds

    @classmethod
    def search(cls, query: str, max_related: int = 5) -> str:
        """
        Query DuckDuckGo's Instant Answer API and return a formatted
        text block suitable for summarisation by an LLM.

        Args:
            query:       The search query string.
            max_related: How many RelatedTopics snippets to include.

        Returns:
            Formatted search results as a string, or an error message.
        """
        params = {
            "q": query,
            "format": "json",
            "no_html": "1",
            "skip_disambig": "1",
            "no_redirect": "1",
        }
        try:
            resp = requests.get(cls.DDG_URL, params=params, timeout=cls.TIMEOUT)
            resp.raise_for_status()
            data: dict = resp.json()
        except requests.Timeout:
            return "⚠️ Search timed out. Try a shorter query."
        except requests.RequestException as exc:
            return f"⚠️ Search error: {exc}"
        except ValueError:
            return "⚠️ Could not parse search results."

        return cls._format(data, max_related)

    @classmethod
    def _format(cls, data: dict, max_related: int) -> str:
        """Build a readable multi-section result string."""
        parts: list[str] = []

        # 1. Instant / calculator answer
        if data.get("Answer"):
            parts.append(f"**Instant Answer:** {data['Answer']}")

        # 2. Abstract (Wikipedia-style summary)
        if data.get("Abstract"):
            source = data.get("AbstractSource", "")
            src_txt = f" *(via {source})*" if source else ""
            parts.append(f"**Overview{src_txt}:** {data['Abstract']}")

        # 3. Infobox key-value pairs
        infobox = data.get("Infobox", {})
        if isinstance(infobox, dict) and infobox.get("content"):
            rows = [
                f"- **{item['label']}:** {item['value']}"
                for item in infobox["content"][:6]
                if item.get("label") and item.get("value")
            ]
            if rows:
                parts.append("**Key Facts:**\n" + "\n".join(rows))

        # 4. Definition
        if data.get("Definition"):
            def_src = data.get("DefinitionSource", "")
            parts.append(
                f"**Definition** *(from {def_src})*: {data['Definition']}"
                if def_src
                else f"**Definition:** {data['Definition']}"
            )

        # 5. Related topics
        related_texts = [
            t["Text"]
            for t in data.get("RelatedTopics", [])
            if isinstance(t, dict) and t.get("Text")
        ][:max_related]

        if related_texts:
            bullet_list = "\n".join(f"• {t}" for t in related_texts)
            parts.append(f"**Related Information:**\n{bullet_list}")

        if not parts:
            return (
                "No structured results found for this query. "
                "The AI will answer from its own knowledge."
            )

        return "\n\n".join(parts)
