"""Ask about something later (local-first fork); offered once follow-ups are switched on in Studio."""

import time
import uuid
import logging
from typing import Any
from datetime import date, datetime, timedelta

from reachy_mini_conversation_app.assistant import timezone
from reachy_mini_conversation_app.household import MAX_TOPICS
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class FollowUp(Tool):
    """Note one thing to ask the person in view about later."""

    name = "follow_up"
    description = (
        "Note something the person in front of you is looking forward to or has coming up, so you can ask how it went: "
        "a trip, an interview, a match, a visit. Only with a clear end, only now and then, and tell them you'll ask. "
        "Never about health, money, arguments, religion, politics or anything they seem to find private, unless they "
        "ask you to."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "about": {"type": "string", "description": "What to ask about, in a few words: 'job interview'."},
            "ask_on": {"type": "string", "description": "The day to ask, after it is over: 2026-12-24."},
        },
        "required": ["about", "ask_on"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Keep it on the person's own entry."""
        logger.info("Tool call: follow_up")
        faces = deps.faces
        person = faces.current if faces is not None else None
        if faces is None or person is None:
            return {"error": "You can't see who this is about, so nothing was noted."}
        about = " ".join(str(kwargs.get("about") or "").split())[:200]
        today = datetime.now(timezone()).date()
        try:
            day = date.fromisoformat(str(kwargs.get("ask_on") or "")[:10])
        except ValueError:
            return {"error": "Give the day to ask as a date like 2026-12-24."}
        if not about:
            return {"error": "What should you ask about?"}
        day = min(max(day, today + timedelta(days=1)), today + timedelta(days=365))
        topic = {"id": uuid.uuid4().hex[:8], "text": about, "ask_on": day.isoformat(), "created": time.time()}

        def change(p: Any) -> None:
            p.topics = [t for t in p.topics if t["text"].casefold() != about.casefold()][-(MAX_TOPICS - 1) :] + [topic]

        faces.store.edit(person.id, change)
        return {"ok": True, "ask_on": f"{day:%A %d %B}", "person": person.name}
