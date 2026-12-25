"""Read a book aloud (local-first fork); offered once Studio has put a book on the robot."""

import asyncio
import logging
from typing import Any

from reachy_mini_conversation_app.books import PASSAGES_A_PAGE
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class ReadBook(Tool):
    """Start, stop and move about in a book."""

    name = "read_book"
    description = (
        "Read the household's books aloud, word for word; the reading starts by itself after your answer. "
        "action 'start': 'read me my book' (no book: the last one, from the bookmark), 'read me Treasure Island', "
        "'read for 20 minutes' (minutes). 'stop'. 'back' or 'forward': some pages. 'chapter': go to one. 'books': "
        "what there is. 'where': which book and chapter. After start, back, forward or chapter say at most a few "
        "words; never read or retell the book yourself."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["start", "stop", "back", "forward", "chapter", "books", "where"],
            },
            "book": {"type": "string", "description": "Words from the title, author or series. Empty: the last one."},
            "from_start": {"type": "boolean", "description": "From the first page instead of the bookmark."},
            "minutes": {"type": "number", "description": "Stop by itself after this long."},
            "pages": {"type": "integer", "description": "For back and forward: how many (default 1)."},
            "chapter": {"type": "integer", "description": "For chapter: its number, 1 is the first."},
        },
        "required": ["action"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Do one action, off the event loop."""
        logger.info("Tool call: read_book action=%s", kwargs.get("action"))
        reader = deps.reader
        if reader is None:
            return {"error": "Reading isn't possible right now."}
        try:
            return await asyncio.to_thread(self._do, reader, str(kwargs.get("action") or ""), kwargs)
        except (TypeError, ValueError):
            return {"error": "Give numbers for minutes, pages and chapter."}

    def _do(self, reader: Any, action: str, args: dict[str, Any]) -> dict[str, Any]:
        if action == "books":
            return {
                "books": [{k: b[k] for k in ("title", "author", "series") if b[k]} for b in reader.library.books()]
            }
        if action == "stop":
            return {"result": "Stopped; the place is kept." if reader.stop() else "Nothing was being read."}
        if action == "where":
            return dict(reader.where())
        wanted = str(args.get("book") or "").strip()
        if action == "start" or reader.book_id is None or wanted:
            found = reader.find(wanted)
            if len(found) != 1:
                titles = [b["title"] for b in (found or reader.library.books())]
                why = "Several match: ask which one." if found else "There is no such book."
                return {"error": why, "books": titles}
            if not reader.start(found[0]["id"], bool(args.get("from_start")), float(args.get("minutes") or 0)):
                return {"error": "That book can't be read."}
        if action in {"back", "forward"}:
            pages = max(1, int(args.get("pages") or 1))
            reader.move(passages=pages * PASSAGES_A_PAGE * (1 if action == "forward" else -1))
        elif action == "chapter":
            reader.move(chapter=int(args.get("chapter") or 1) - 1)
        elif action != "start":
            return {"error": f"unknown action {action!r}"}
        if not reader.reading:
            reader.start(reader.book_id)
        return {**reader.where(), "next": "The reading starts by itself when you stop talking."}
