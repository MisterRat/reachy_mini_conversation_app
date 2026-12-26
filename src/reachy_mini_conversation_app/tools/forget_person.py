"""Face recognition tool ``forget_person`` (see faces.py); offered while face recognition is on."""

import logging
from typing import Any

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


def _facts(value: Any) -> list[str]:
    """Split "a; b; c" into facts."""
    return [part.strip() for part in str(value or "").replace("\n", ";").split(";") if part.strip()]


class ForgetPerson(Tool):
    """Forget someone completely (their faceprints, name and everything you remembered about them), when they ask you to or the household asks you to."""

    name = "forget_person"
    description = "Forget someone completely (their faceprints, name and everything you remembered about them), when they ask you to or the household asks you to."
    parameters_schema = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Their name, only if it isn't the person in front of you (optional).",
            },
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Run it against the face watcher."""
        faces = deps.faces
        logger.info("Tool call: forget_person")
        if faces is None:
            return {"error": "Face recognition is off."}
        result: dict[str, Any] = faces.forget(str(kwargs.get("name") or "").strip() or None)
        return result
