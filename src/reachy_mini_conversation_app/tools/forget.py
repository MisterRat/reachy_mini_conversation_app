"""Forget something Reachy remembers about a person (see faces.py)."""

import logging
from typing import Any

from reachy_mini_conversation_app.tools.remember import NEEDS_FACES
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class Forget(Tool):
    """Remove something you remember about the person you are talking with."""

    name = "forget"
    description = (
        "Remove something you remember about the person in front of you (or the one you name). Call it when they ask "
        "you to forget something, or when it is no longer true. Match by a phrase in the fact."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "A short phrase in the fact to remove (any case)."},
            "name": {
                "type": "string",
                "description": "Who it is about, only if it isn't the person in front of you (optional).",
            },
        },
        "required": ["query"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Forget one fact about a person."""
        query = kwargs.get("query")
        if not isinstance(query, str) or not query.strip():
            return {"error": "query must be a non-empty string"}
        faces = deps.faces
        if faces is None:
            return {"error": NEEDS_FACES}
        result: dict[str, Any] = faces.forget_detail(query, str(kwargs.get("name") or "").strip() or None)
        logger.info("Tool call: forget (%s)", "done" if result.get("ok") else result.get("error"))
        return result
