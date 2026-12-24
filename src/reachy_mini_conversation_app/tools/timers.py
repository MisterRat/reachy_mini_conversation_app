"""Timers, alarms and reminders, kept and rung by the robot itself (local-first fork)."""

import asyncio
import logging
from typing import Any
from datetime import datetime

from reachy_mini_conversation_app.assistant import DAYS, describe, timezone, parse_when
from reachy_mini_conversation_app.daemon_api import DaemonApiError, daemon_request
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

_AGENDA = "/api/agenda"


class Timers(Tool):
    """Set, list, cancel, stop and snooze timers, alarms and reminders."""

    name = "timers"
    description = (
        "Timers, alarms and reminders. The robot rings by itself, even if this conversation ends. "
        "action 'set': a timer for a length of time ('10 minutes for the pasta': kind timer, minutes 10, label pasta), "
        "an alarm to wake or alert at a time ('wake me at 7 on weekdays': kind alarm, at 07:00, days mon to fri), or a "
        "reminder of something ('remind me to call Ann at 3' : kind reminder, at 15:00, label call Ann). "
        "action 'list': what is set and how long is left. 'cancel': delete one by its label or kind, or all. "
        "'stop': stop what is ringing now. 'snooze': stop it and ring again in some minutes."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["set", "list", "cancel", "stop", "snooze"]},
            "kind": {"type": "string", "enum": ["timer", "alarm", "reminder"]},
            "label": {
                "type": "string",
                "description": "What it is for, in a few words. For cancel: which one, or 'all'.",
            },
            "hours": {"type": "number", "description": "Length from now: hours, added to minutes and seconds."},
            "minutes": {
                "type": "number",
                "description": "Length from now: minutes. For snooze: how long (default 10).",
            },
            "seconds": {"type": "number", "description": "Length from now: seconds."},
            "at": {
                "type": "string",
                "description": "Clock time, 24-hour: '07:00' for the next time it is seven, or '2026-12-24T07:00'.",
            },
            "days": {
                "type": "array",
                "items": {"type": "string", "enum": list(DAYS)},
                "description": "Only to repeat every week on these days (all seven: every day).",
            },
        },
        "required": ["action"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Do one action, off the event loop."""
        action = str(kwargs.get("action") or "")
        logger.info("Tool call: timers action=%s kind=%s", action, kwargs.get("kind"))
        try:
            return await asyncio.to_thread(self._do, deps, action, kwargs)
        except DaemonApiError as e:
            return {"error": e.detail or str(e)}
        except (TypeError, ValueError) as e:
            return {"error": f"That time wasn't understood ({e}). Use minutes, or at '07:00'."}

    def _do(self, deps: ToolDependencies, action: str, args: dict[str, Any]) -> dict[str, Any]:
        robot = deps.reachy_mini
        now = datetime.now(timezone())
        if action == "set":
            return self._set(robot, args, now)
        if action == "stop":
            stopped = daemon_request(robot, f"{_AGENDA}/stop", method="POST", payload={})["stopped"]
            return (
                {"stopped": [i["label"] or i["kind"] for i in stopped]}
                if stopped
                else {"result": "Nothing is ringing."}
            )
        if action == "snooze":
            minutes = float(args.get("minutes") or 10)
            again = daemon_request(robot, f"{_AGENDA}/snooze", method="POST", payload={"minutes": minutes})["snoozed"]
            return {"result": f"Rings again in {minutes:g} minutes."} if again else {"result": "Nothing is ringing."}
        items = daemon_request(robot, _AGENDA)["items"]
        if action == "list":
            return {"set": [describe(i, now) for i in items]} if items else {"result": "Nothing is set."}
        if action == "cancel":
            return self._cancel(robot, args, items, now)
        return {"error": f"unknown action {action!r}"}

    def _set(self, robot: Any, args: dict[str, Any], now: datetime) -> dict[str, Any]:
        length = sum(float(args.get(unit) or 0) * s for unit, s in (("hours", 3600), ("minutes", 60), ("seconds", 1)))
        at = str(args.get("at") or "").strip()
        kind = str(args.get("kind") or ("alarm" if at else "timer"))
        body: dict[str, Any] = {"kind": kind, "label": str(args.get("label") or "")}
        if at:  # a time wins: models like to fill in zeros, or the length as well
            if kind == "timer":
                body["kind"] = "alarm"
            body["at"], days = parse_when(at, list(args.get("days") or []), now)
            body["tz"] = str(now.tzinfo)
            if days:
                body["days"] = days
        elif length > 0:
            body["seconds"] = length
        else:
            return {"error": "Ask the user how long, or at what time."}
        made = daemon_request(robot, f"{_AGENDA}/items", method="POST", payload=body)
        made["seconds_left"] = made["due"] - now.timestamp()
        return {"set": describe(made, now)}

    def _cancel(self, robot: Any, args: dict[str, Any], items: list[dict[str, Any]], now: datetime) -> dict[str, Any]:
        label = " ".join(str(args.get("label") or "").split()).casefold()
        kind = str(args.get("kind") or "")
        found = [i for i in items if not kind or i["kind"] == kind]
        if label and label != "all":
            exact = [i for i in found if i["label"].casefold() == label]
            found = exact or [i for i in found if label in i["label"].casefold()]
        if not found:
            return {"error": "No such timer, alarm or reminder.", "set": [describe(i, now) for i in items]}
        if len(found) > 1 and label != "all":
            return {"error": "Several match: ask the user which one.", "set": [describe(i, now) for i in found]}
        for item in found:
            daemon_request(robot, f"{_AGENDA}/items/{item['id']}", method="DELETE")
        return {"cancelled": [describe(i, now) for i in found]}
