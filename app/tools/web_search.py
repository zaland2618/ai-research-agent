"""Web search tool.

Two providers, both with a usable free tier:

* Tavily  -- https://tavily.com   ~1000 credits/month free, no card, returns
             clean summarised snippets built for LLMs. Default.
* SerpAPI -- https://serpapi.com  100 searches/month free, raw Google results.

Set SEARCH_PROVIDER=none (or leave the API key blank) to fall back to a stub
that returns clearly-labelled placeholder results instead of failing the run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from app.config import Settings

TAVILY_URL = "https://api.tavily.com/search"
SERPAPI_URL = "https://serpapi.com/search"


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str

    def to_dict(self) -> dict[str, str]:
        return {"title": self.title, "url": self.url, "snippet": self.snippet}


class WebSearchTool:
    """Provider-agnostic search. ``__call__`` returns results, ``as_text``
    formats them for an LLM prompt."""

    name = "web_search"
    description = (
        "Search the public web for current information. Use a focused, "
        "keyword-style query. Returns titles, URLs and snippets."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query, e.g. 'EU AI Act enforcement timeline 2026'",
            }
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.provider = self._resolve_provider(settings)

    @staticmethod
    def _resolve_provider(settings: Settings) -> str:
        if settings.search_provider == "tavily" and settings.tavily_api_key:
            return "tavily"
        if settings.search_provider == "serpapi" and settings.serpapi_api_key:
            return "serpapi"
        return "none"

    def openai_schema(self) -> dict[str, Any]:
        """This tool, as an OpenAI tool-calling definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def __call__(self, query: str, max_results: int | None = None) -> list[SearchResult]:
        limit = max_results or self._settings.search_max_results
        if self.provider == "tavily":
            return self._tavily(query, limit)
        if self.provider == "serpapi":
            return self._serpapi(query, limit)
        return self._stub(query, limit)

    def as_text(self, query: str, max_results: int | None = None) -> str:
        results = self(query, max_results)
        if not results:
            return f"No results for {query!r}."
        return "\n\n".join(
            f"[{i}] {r.title}\nURL: {r.url}\n{r.snippet}" for i, r in enumerate(results, 1)
        )

    # -- providers ---------------------------------------------------------
    def _tavily(self, query: str, limit: int) -> list[SearchResult]:
        response = httpx.post(
            TAVILY_URL,
            json={
                "api_key": self._settings.tavily_api_key,
                "query": query,
                "max_results": limit,
                "search_depth": "basic",
                "include_answer": False,
            },
            timeout=30.0,
        )
        response.raise_for_status()
        return [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=(item.get("content") or "")[:1000],
            )
            for item in response.json().get("results", [])
        ]

    def _serpapi(self, query: str, limit: int) -> list[SearchResult]:
        response = httpx.get(
            SERPAPI_URL,
            params={
                "api_key": self._settings.serpapi_api_key,
                "q": query,
                "num": limit,
                "engine": "google",
            },
            timeout=30.0,
        )
        response.raise_for_status()
        return [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("link", ""),
                snippet=(item.get("snippet") or "")[:1000],
            )
            for item in response.json().get("organic_results", [])[:limit]
        ]

    def _stub(self, query: str, limit: int) -> list[SearchResult]:
        return [
            SearchResult(
                title=f"[stub result {i}] {query}",
                url=f"https://example.com/search?q={query.replace(' ', '+')}&r={i}",
                snippet=(
                    f"Placeholder snippet {i} for {query!r}. No search provider is "
                    "configured -- set TAVILY_API_KEY or SERPAPI_API_KEY for real results."
                ),
            )
            for i in range(1, min(limit, 3) + 1)
        ]
