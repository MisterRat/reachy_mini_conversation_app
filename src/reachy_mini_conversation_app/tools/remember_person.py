"""Face recognition tool ``remember_person`` (see faces.py); offered while face recognition is on."""

import logging
from typing import Any

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


def _facts(value: Any) -> list[str]:
    """Split "a; b; c" into facts."""
    return [part.strip() for part in str(value or "").replace("\n", ";").split(";") if part.strip()]


class RememberPerson(Tool):
    """Save the person in front of you so you recognise them next time: their name and the basics you learned (who they are, how they know people here, what they like)."""

    name = "remember_person"
    description = "Save the person in front of you so you recognise them next time: their name and the basics you learned (who they are, how they know people here, what they like). Call it as soon as you know their name, also for someone you were told is new, and when you took someone for the wrong person."
    parameters_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Their name, as they like to be called."},
            "details": {
                "type": "string",
                "description": "What you learned about them, as short facts separated by semicolons (may be empty).",
            },
            "same_person": {
                "type": "boolean",
                "description": "Only when you greeted them by another name: true if it IS that person and you just had the name wrong (it is renamed); false (default) if they are someone else.",
            },
        },
        "required": ["name"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Run it against the face watcher."""
        faces = deps.faces
        logger.info("Tool call: remember_person")
        if faces is None:
            return {"error": "Face recognition is off."}
        result: dict[str, Any] = faces.remember(
            str(kwargs.get("name") or ""), _facts(kwargs.get("details")), correction=bool(kwargs.get("same_person"))
        )
        return result
