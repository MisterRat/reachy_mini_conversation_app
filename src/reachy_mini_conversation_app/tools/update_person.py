"""Face recognition tool ``update_person`` (see faces.py); offered while face recognition is on."""

import logging
from typing import Any

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


def _facts(value: Any) -> list[str]:
    """Split "a; b; c" into facts."""
    return [part.strip() for part in str(value or "").replace("\n", ";").split(";") if part.strip()]


class UpdatePerson(Tool):
    """Add lasting facts you learned about someone you know: the person in front of you, or the one you name."""

    name = "update_person"
    description = (
        "Add lasting facts you learned about someone you know: the person in front of you, or the one you name."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "details": {"type": "string", "description": "The new facts, short, separated by semicolons."},
            "name": {
                "type": "string",
                "description": "Their name, only if it isn't the person in front of you (optional).",
            },
        },
        "required": ["details"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Run it against the face watcher."""
        faces = deps.faces
        logger.info("Tool call: update_person")
        if faces is None:
            return {"error": "Face recognition is off."}
        result: dict[str, Any] = faces.add_details(
            _facts(kwargs.get("details")), str(kwargs.get("name") or "").strip() or None
        )
        return result
