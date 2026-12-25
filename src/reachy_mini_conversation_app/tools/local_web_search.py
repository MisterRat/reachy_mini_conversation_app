"""Web search through a SearXNG server the user chooses (local-first fork).

Offered once ``REACHY_MINI_SEARCH_URL`` names the server, e.g. a SearXNG on your
own machine (``http://search-server.local:8888``). The search words go to that server
only; what it asks in turn is up to its own settings. SearXNG must allow the
JSON format (``search: formats: [html, json]`` in its settings.yml).
"""

import os
import logging
from typing import Any

import httpx

from reachy_mini_conversation_app.local_first import SEARCH_URL_ENV, LOCAL_SEARCH_TOOL
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

_TIMEOUT_S = 8.0
_MAX_RESULTS = 5
_MAX_SNIPPET = 300


def search_url() -> str:
    """Return the configured SearXNG address, or an empty string."""
    return os.environ.get(SEARCH_URL_ENV, "").strip().rstrip("/")


class LocalWebSearch(Tool):
    """Search the web through the user's own SearXNG server."""

    name = LOCAL_SEARCH_TOOL
    description = (
        "Search the web for current information (news, facts, opening hours, prices) through the user's own "
        "search server. Use it when the answer may have changed recently or you don't know it. Summarise the "
        "results in a sentence or two; don't read out links."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for, in a few words."},
        },
        "required": ["query"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Return the top results for the query."""
        query = str(kwargs.get("query") or "").strip()
        base = search_url()
        logger.info("Tool call: local_web_search query=%r", query)
        if not query:
            return {"error": "Nothing to search for."}
        if not base:
            return {"error": "Web search isn't set up: no search server address."}
        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT_S, follow_redirects=True) as client:
                response = await client.get(f"{base}/search", params={"q": query, "format": "json"})
                response.raise_for_status()
                payload = response.json()
        except httpx.HTTPStatusError as exc:
            hint = " (is the JSON format enabled in its settings?)" if exc.response.status_code == 403 else ""
            return {"error": f"The search server refused: HTTP {exc.response.status_code}{hint}."}
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Web search failed: %s", exc)
            return {"error": "The search server didn't answer."}
        results = [
            {
                "title": str(item.get("title") or ""),
                "snippet": str(item.get("content") or "")[:_MAX_SNIPPET],
                "url": str(item.get("url") or ""),
            }
            for item in payload.get("results", [])[:_MAX_RESULTS]
            if isinstance(item, dict)
        ]
        answers = [str(a) for a in payload.get("answers", []) if a][:2]
        if not results and not answers:
            return {"query": query, "results": [], "note": "No results."}
        return {"query": query, "answers": answers, "results": results}
