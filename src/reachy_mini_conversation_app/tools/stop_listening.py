"""Give people some privacy: microphone and camera off in this app for a while (local-first fork)."""

import logging
from typing import Any

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

DEFAULT_MINUTES = 60.0


class StopListening(Tool):
    """Switch the microphone and the camera off for some minutes."""

    name = "stop_listening"
    description = (
        "Stop listening and looking for a while, when the user asks for privacy or not to be listened to ('give us an "
        "hour', 'stop listening'). Not for ending the conversation or sleeping. You will hear nothing until the time "
        "is up or someone touches an antenna: say goodbye in one short sentence that tells them so."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "minutes": {"type": "number", "description": "How long, at most 1440 (default 60)."},
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Start the pause at once; the reply is still spoken."""
        if deps.listening is None:
            return {"error": "stop_listening is unavailable in this runtime"}
        try:
            minutes = min(max(float(kwargs.get("minutes") or DEFAULT_MINUTES), 1.0), 24 * 60.0)
        except (TypeError, ValueError):
            minutes = DEFAULT_MINUTES
        logger.info("Tool call: stop_listening minutes=%.0f", minutes)
        deps.listening.pause(minutes)
        return {"not_listening_for_minutes": round(minutes), "or_until": "someone touches an antenna"}
