"""The household's calendar, read-only (local-first fork); offered once a calendar link is set in Studio."""

import asyncio
import logging
from typing import Any
from datetime import date, datetime, timedelta

from reachy_mini_conversation_app import feeds
from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.assistant import timezone
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

MOST = 20


class ReadCalendar(Tool):
    """Say what is in the calendar."""

    name = "read_calendar"
    description = (
        "What is in the household's calendar: 'what's on tomorrow?', 'when is the dentist?', 'am I free on Friday?'. "
        "Read-only: you can't add or change events; offer a reminder instead. Say the events in a sentence or two."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "day": {
                "type": "string",
                "description": "The first day: 'today' (default), 'tomorrow', or a date like 2026-12-24.",
            },
            "days": {"type": "integer", "description": "How many days from then on (default 1, at most 366)."},
            "about": {
                "type": "string",
                "description": "Only events with these words, e.g. 'dentist'. Looks a year ahead unless days is given.",
            },
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Read it live; nothing is kept."""
        logger.info("Tool call: read_calendar")
        now = datetime.now(timezone())
        about = str(kwargs.get("about") or "").casefold().split()
        wanted = str(kwargs.get("day") or "today").strip().lower()
        try:
            first = {"today": now.date(), "tomorrow": now.date() + timedelta(days=1)}.get(
                wanted
            ) or date.fromisoformat(wanted[:10])
            days = min(max(int(kwargs.get("days") or (366 if about else 1)), 1), 366)
            after = datetime.combine(first, datetime.min.time(), now.tzinfo)
            before = after + timedelta(days=days)
        except (TypeError, ValueError, OverflowError):
            return {"error": "Give the day as today, tomorrow or a date like 2026-12-24."}
        links = feeds.calendar_links(config.INSTANCE_PATH)
        events, problems = await asyncio.to_thread(feeds.calendar_events, links, after, before)
        if about:
            events = [(n, e) for n, e in events if all(w in f"{e.title} {e.place}".casefold() for w in about)]
        said: dict[str, Any] = {
            "from": f"{first:%A %d %B %Y}",
            "days": days,
            "events": [feeds.say_event(e, n if len(links) > 1 else "") for n, e in events[:MOST]],
        }
        if len(events) > MOST:
            said["more"] = f"{len(events) - MOST} more, not listed"
        if problems:
            said["could_not_read"] = problems
        return said
