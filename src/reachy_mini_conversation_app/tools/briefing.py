"""The day in short: weather, calendar, reminders (local-first fork); offered once switched on in Studio."""

import logging
from typing import Any

from reachy_mini_conversation_app.household import mark_briefed, briefing_facts
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class Briefing(Tool):
    """Gather today's facts."""

    name = "briefing"
    description = (
        "The day in short: weather, calendar and reminders together. For 'what's my day like?', 'give me my "
        "briefing'. Say it in three or four sentences, most useful first, and invent nothing."
    )
    parameters_schema = {"type": "object", "properties": {}, "required": []}

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Gather it now, and don't give it again by itself today."""
        logger.info("Tool call: briefing")
        facts = await briefing_facts(deps)
        mark_briefed(deps)
        return facts
