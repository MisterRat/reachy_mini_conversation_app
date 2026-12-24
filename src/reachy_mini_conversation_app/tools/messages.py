"""Messages for someone Reachy knows, given when it sees them (local-first fork); needs face recognition."""

import logging
from typing import Any
from datetime import datetime

from reachy_mini_conversation_app import household
from reachy_mini_conversation_app.assistant import timezone, parse_when
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class Messages(Tool):
    """Leave, read and take back messages."""

    name = "messages"
    description = (
        "Messages for a person, which you give them by yourself the next time you see them: 'when you see Sam, tell "
        "him the parcel came', 'remind Ann to call the bank when she gets home'. action 'leave': to and text. "
        "'read': the messages for the person in front of you, if they ask. 'waiting': who has messages waiting. "
        "'take_back': delete what the person in front of you left for someone. For a reminder at a time, use timers."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["leave", "read", "waiting", "take_back"]},
            "to": {"type": "string", "description": "Who it is for: a name you know."},
            "text": {"type": "string", "description": "The message, complete, as they should hear it."},
            "not_before": {
                "type": "string",
                "description": "Only from this time on: '18:00', or '2026-12-24T18:00' (optional).",
            },
        },
        "required": ["action"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Do one action on the people store."""
        action = str(kwargs.get("action") or "")
        logger.info("Tool call: messages action=%s", action)
        faces = deps.faces
        if faces is None:
            return {"error": "Face recognition isn't running, so you wouldn't know when you see them."}
        store, here = faces.store, faces.current
        now = datetime.now(timezone())
        if action == "waiting":
            return {"waiting": {p.name: len(p.messages) for p in store.all() if p.messages}}
        if action == "read":
            if here is None:
                return {"error": "You can't see who is asking. Ask them to look at you."}
            due = household.waiting(here, now.timestamp())
            household.drop(store, here.id, [m["id"] for m in due])
            return {"for": here.name, "messages": [{"from": m["from"] or "not said", "text": m["text"]} for m in due]}

        name = str(kwargs.get("to") or "").strip()
        person = store.find_by_name(name) if name else None
        if person is None:
            known = sorted(p.name for p in store.all())
            return {"error": f"You don't know exactly one person called {name or '(nobody)'}.", "you_know": known}
        if action == "take_back":
            sender = here.name if here is not None else ""
            mine = [m["id"] for m in person.messages if sender and m["from"] == sender]
            household.drop(store, person.id, mine)
            return {"deleted": len(mine), "note": "Only messages left by the person in front of you are deleted."}
        if action != "leave":
            return {"error": f"unknown action {action!r}"}
        text = str(kwargs.get("text") or "").strip()
        if not text:
            return {"error": "Ask the user what the message is."}
        not_before = 0.0
        if kwargs.get("not_before"):
            try:
                at, _days = parse_when(str(kwargs["not_before"]), [], now)
            except ValueError:
                return {"error": "That time wasn't understood. Use '18:00' or '2026-12-24T18:00'."}
            not_before = datetime.fromisoformat(at).replace(tzinfo=now.tzinfo).timestamp()
        if here is not None and here.id == person.id and not not_before:
            return {"error": f"{person.name} is in front of you now. Use timers, or ask from what time on."}
        problem = household.add_message(store, person, text, here.name if here is not None else "", not_before)
        if problem:
            return {"error": problem}
        return {"ok": True, "result": f"{person.name} gets it when you see them (deleted after 30 days if you don't)."}
