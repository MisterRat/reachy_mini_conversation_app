"""Shopping, to-do and other lists, kept by the robot itself (local-first fork)."""

import asyncio
import logging
from typing import Any

from reachy_mini_conversation_app.daemon_api import DaemonApiError, daemon_request
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

_AGENDA = "/api/agenda"
DEFAULT_LIST = "shopping"


class Lists(Tool):
    """Add to, read, and take things off the lists."""

    name = "lists"
    description = (
        "The household's lists: shopping, to-do, notes or any other name. Use it for 'add milk', 'what's on my list', "
        "'we have eggs, take them off', 'note that the plumber comes Friday' (list notes). "
        "Reading aloud: say the entries in a sentence, and only the number first if there are more than ten."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["add", "remove", "read", "delete_list"],
                "description": "delete_list throws a whole list away: only when the user clearly asks for that.",
            },
            "list": {"type": "string", "description": "The list's name (default: shopping)."},
            "entries": {
                "type": "array",
                "items": {"type": "string"},
                "description": "What to add or remove, one thing each: ['milk', 'eggs'].",
            },
        },
        "required": ["action"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Do one action, off the event loop."""
        logger.info("Tool call: lists action=%s", kwargs.get("action"))
        try:
            return await asyncio.to_thread(self._do, deps.reachy_mini, kwargs)
        except DaemonApiError as e:
            return {"error": e.detail or str(e)}

    def _do(self, robot: Any, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "")
        name = " ".join(str(args.get("list") or DEFAULT_LIST).split())
        raw = args.get("entries") or []
        entries = [str(e).strip() for e in ([raw] if isinstance(raw, str) else raw) if str(e).strip()]
        if action == "add":
            if not entries:
                return {"error": "Ask the user what to add."}
            lists = daemon_request(
                robot, f"{_AGENDA}/lists/add", method="POST", payload={"name": name, "entries": entries}
            )["lists"]
            return {"added": entries, "now_on_the_list": len(self._of(lists, name))}
        if action == "read":
            lists = daemon_request(robot, _AGENDA)["lists"]
            on_it = self._of(lists, name)
            return {"list": name, "entries": on_it, "all_lists": sorted(lists)} if on_it else {
                "result": f"The {name} list is empty.", "all_lists": sorted(lists)}  # fmt: skip
        if action == "remove":
            if not entries:
                return {"error": "Ask the user what to take off."}
            removed: list[str] = []
            missing: list[str] = []
            for entry in entries:
                (removed if self._remove(robot, name, entry) else missing).append(entry)
            result: dict[str, Any] = {"removed": removed}
            if missing:
                result.update(not_on_the_list=missing, entries=self._of(daemon_request(robot, _AGENDA)["lists"], name))
            return result
        if action == "delete_list":
            return {"deleted": name} if self._remove(robot, name, None) else {"error": f"There is no {name} list."}
        return {"error": f"unknown action {action!r}"}

    @staticmethod
    def _of(lists: dict[str, list[dict[str, str]]], name: str) -> list[str]:
        return next(([e["text"] for e in v] for k, v in lists.items() if k.casefold() == name.casefold()), [])

    @staticmethod
    def _remove(robot: Any, name: str, entry: str | None) -> bool:
        body = {"name": name} if entry is None else {"name": name, "entry": entry}
        try:
            daemon_request(robot, f"{_AGENDA}/lists/remove", method="POST", payload=body)
        except DaemonApiError as e:
            if e.status_code == 404:
                return False
            raise
        return True
