"""Remember a fact about the person Reachy is talking with (kept with that person, see faces.py)."""

import logging
from typing import Any

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

NEEDS_FACES = (
    "Memories are kept with the person they are about, so Reachy needs to know who it is talking with: "
    "Recognise people is off."
)


class Remember(Tool):
    """Save one short fact about the person you are talking with."""

    name = "remember"
    description = (
        "Save ONE short, lasting fact about the person in front of you (or the one you name), kept with that person "
        "for next time: preferences, hobbies, projects, important people, plans. Keep it under one sentence. Do not "
        "save sensitive data (passwords, addresses, payment info, health diagnoses) or fleeting details. Use it "
        'silently; acknowledge naturally without saying "I will remember that".'
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "fact": {
                "type": "string",
                "description": 'A short, third-person statement, such as "Has a dog named Mochi". One fact per call.',
            },
            "name": {
                "type": "string",
                "description": "Who it is about, only if it isn't the person in front of you (optional).",
            },
        },
        "required": ["fact"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Save one fact with the person it is about."""
        fact = kwargs.get("fact")
        if not isinstance(fact, str) or not fact.strip():
            return {"error": "fact must be a non-empty string"}
        faces = deps.faces
        if faces is None:
            return {"error": NEEDS_FACES}
        result: dict[str, Any] = faces.add_details([fact.strip()], str(kwargs.get("name") or "").strip() or None)
        logger.info("Tool call: remember (%s)", "saved" if result.get("ok") else result.get("error"))
        return result
