"""Reading books aloud, word for word (local-first fork).

Studio turns a book (ePub, PDF, plain text) into chapters of short passages and
puts it in ``books/<id>.json`` in the app's folder. The text goes straight to the
voice, never through the AI, so nothing is made up or left out; that needs the
built-in voice (voice_bridge.py).

Between two passages Reachy listens for a moment. Whoever says something is
answered as always, and the reading goes on after it, unless they asked to stop.
Touching an antenna stops it too. The place in each book is kept in
``books/bookmarks.json`` until the book is deleted.
"""

from __future__ import annotations
import re
import json
import math
import time
import logging
import threading
from typing import Any
from pathlib import Path
from collections.abc import Callable, Awaitable

from reachy_mini_conversation_app.voice_bridge import read_bridge_settings


logger = logging.getLogger(__name__)

BOOK_TOOL = "read_book"
FOLDER = "books"
BOOKMARKS_FILE = "bookmarks.json"
PASSAGES_A_PAGE = 3
AFTER_TALK_S = 5.0  # someone said something: this long without a word before reading on
MAX_FAILURES = 3
TOUCH_RAD = 0.26
TOUCH_POLLS = 3
_BOOK_ID = re.compile(r"[0-9a-f]{8,32}")


class Library:
    """The books on the robot, and the place in each."""

    def __init__(self, instance_path: str | Path | None) -> None:
        """Use the ``books`` folder of *instance_path*."""
        self.folder = None if instance_path is None else Path(instance_path).expanduser() / FOLDER
        self._open: tuple[str, dict[str, Any]] | None = None

    def books(self) -> list[dict[str, Any]]:
        """Return each book's id, title, author, series, chapter titles and place, last read first."""
        if self.folder is None or not self.folder.is_dir():
            return []
        found = []
        marks = self.marks()
        for path in self.folder.glob("*.json"):
            if not _BOOK_ID.fullmatch(path.stem):
                continue
            book = self.open(path.stem)
            if book is not None:
                mark = marks.get(path.stem, {})
                found.append(
                    {
                        **{k: str(book.get(k) or "") for k in ("title", "author", "series")},
                        "id": path.stem,
                        "chapters": len(book["chapters"]),
                        "chapter": mark.get("chapter", 0),
                        "read_at": mark.get("at", 0.0),
                    }
                )
        return sorted(found, key=lambda b: (-b["read_at"], b["title"].casefold()))

    def open(self, book_id: str) -> dict[str, Any] | None:
        """Return a whole book: {"title", ..., "chapters": [{"title", "passages"}]}."""
        if self._open is not None and self._open[0] == book_id:
            return self._open[1]
        if self.folder is None or not _BOOK_ID.fullmatch(book_id):
            return None
        try:
            book = json.loads((self.folder / f"{book_id}.json").read_text(encoding="utf-8"))
            chapters = [
                {"title": str(c.get("title") or ""), "passages": [str(p) for p in c["passages"] if str(p).strip()]}
                for c in book["chapters"]
            ]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            logger.warning("Book %s can't be read", book_id)
            return None
        book["chapters"] = [c for c in chapters if c["passages"]]
        if not book["chapters"]:
            return None
        self._open = (book_id, book)
        return dict(book)

    def marks(self) -> dict[str, Any]:
        """Return the place in each book: {id: {"chapter", "passage", "at"}}."""
        try:
            marks = json.loads(self._marks_file().read_text(encoding="utf-8"))
            return marks if isinstance(marks, dict) else {}
        except (OSError, ValueError):
            return {}

    def _marks_file(self) -> Path:
        return (self.folder or Path()) / BOOKMARKS_FILE

    def mark(self, book_id: str, chapter: int, passage: int) -> None:
        """Keep the place in a book; books that are gone lose theirs."""
        if self.folder is None:
            return
        marks = {k: v for k, v in self.marks().items() if (self.folder / f"{k}.json").exists()}
        marks[book_id] = {"chapter": chapter, "passage": passage, "at": time.time()}
        tmp = self._marks_file().with_suffix(".tmp")
        tmp.write_text(json.dumps(marks), encoding="utf-8")
        tmp.replace(self._marks_file())


def books_ready(instance_path: str | Path | None) -> bool:
    """Whether there is a book to read and a voice that reads word for word."""
    folder = None if instance_path is None else Path(instance_path).expanduser() / FOLDER
    if folder is None or not folder.is_dir():
        return False
    return (
        any(_BOOK_ID.fullmatch(p.stem) for p in folder.glob("*.json")) and read_bridge_settings(instance_path).enabled
    )


class Reader:
    """Reads one book, a passage at a time."""

    def __init__(
        self,
        instance_path: str | Path | None,
        antennas: Callable[[], tuple[Any, Any]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """*antennas* returns (where they are, where they were told to be), to notice a hand on one."""
        self.library = Library(instance_path)
        self._antennas, self._clock = antennas, clock
        self._lock = threading.Lock()
        self.book_id: str | None = None
        self.reading = False
        self._chapter = self._passage = 0
        self._stop_at = math.inf
        self._failures = 0
        self._watching = False
        self._turn = 0  # goes up when the place is changed by hand

    # ------------------------------------------------------------ for the tool

    def find(self, name: str) -> list[dict[str, Any]]:
        """Return the books *name* may mean; the last one read when it is empty."""
        books = self.library.books()
        words = re.findall(r"\w+", name.casefold())
        if not words:
            return books[:1]
        texts = {b["id"]: f"{b['title']} {b['author']} {b['series']}".casefold() for b in books}
        exact = [b for b in books if b["title"].casefold() == name.strip().casefold()]
        return exact or [b for b in books if all(w in texts[b["id"]] for w in words)]

    def start(self, book_id: str, from_start: bool = False, minutes: float = 0.0) -> bool:
        """Read from the bookmark on, or from the beginning; for *minutes*, or until stopped."""
        book = self.library.open(book_id)
        if book is None:
            return False
        mark = {} if from_start else self.library.marks().get(book_id, {})
        with self._lock:
            self.book_id, self.reading, self._failures = book_id, True, 0
            self._stop_at = self._clock() + minutes * 60 if minutes > 0 else math.inf
            self._go(book, int(mark.get("chapter", 0)), int(mark.get("passage", 0)))
            watch, self._watching = not self._watching, True
        if watch:  # one at a time, however often it is started
            threading.Thread(target=self._watch_touch, name="book-touch", daemon=True).start()
        return True

    def stop(self) -> bool:
        """Stop; the place is kept. Return whether it was reading."""
        with self._lock:
            was, self.reading = self.reading, False
            return was

    def _go(self, book: dict[str, Any], chapter: int, passage: int) -> None:
        chapters = book["chapters"]
        self._chapter = min(max(chapter, 0), len(chapters) - 1)
        self._passage = min(max(passage, 0), len(chapters[self._chapter]["passages"]) - 1)
        self._turn += 1

    def move(self, passages: int = 0, chapter: int | None = None) -> bool:
        """Go back or on by some passages, or to the start of a chapter (0 is the first)."""
        book = self.library.open(self.book_id or "")
        if book is None or self.book_id is None:
            return False
        with self._lock:
            if chapter is not None:
                self._go(book, chapter, 0)
            else:
                at, target = self._chapter, self._passage + passages
                while target < 0 and at > 0:
                    at -= 1
                    target += len(book["chapters"][at]["passages"])
                while target >= len(book["chapters"][at]["passages"]) and at < len(book["chapters"]) - 1:
                    target -= len(book["chapters"][at]["passages"])
                    at += 1
                self._go(book, at, target)
            self.library.mark(self.book_id, self._chapter, self._passage)
        return True

    def where(self) -> dict[str, Any]:
        """Say which book and where in it."""
        book = self.library.open(self.book_id or "")
        if book is None:
            return {"reading": False}
        chapter = book["chapters"][self._chapter]
        return {
            "reading": self.reading,
            "title": book.get("title") or "",
            "author": book.get("author") or "",
            "chapter": self._chapter + 1,
            "chapters": len(book["chapters"]),
            "chapter_title": chapter["title"],
            "percent_of_chapter": round(100 * self._passage / len(chapter["passages"])),
        }

    # ------------------------------------------------------------ reading

    def _next(self) -> tuple[str, int] | None:
        with self._lock:
            if not self.reading or self.book_id is None:
                return None
            if self._clock() >= self._stop_at:
                self.reading = False
                logger.info("Reading: the time is up")
                return None
            book = self.library.open(self.book_id)
            if book is None:  # deleted meanwhile
                self.reading = False
                return None
            chapter = book["chapters"][self._chapter]
            text = chapter["passages"][self._passage]
            title = chapter["title"].strip()
            if self._passage == 0 and title and not text.casefold().startswith(title.casefold()):
                text = f"{title.rstrip('.')}. {text}"
            return text, self._turn

    def _heard(self, turn: int) -> None:
        with self._lock:
            self._failures = 0
            if turn != self._turn or self.book_id is None:
                return  # someone went elsewhere in the book meanwhile
            book = self.library.open(self.book_id)
            if book is None:
                return
            if self._passage + 1 < len(book["chapters"][self._chapter]["passages"]):
                self._passage += 1
            elif self._chapter + 1 < len(book["chapters"]):
                self._chapter, self._passage = self._chapter + 1, 0
            else:
                self.reading = False
                self._chapter = self._passage = 0  # next time from the beginning
                logger.info("Reading: the end of the book")
            self.library.mark(self.book_id, self._chapter, self._passage)

    async def step(self, read_aloud: Callable[[str], Awaitable[bool]], last_talk: float) -> None:
        """Read the next passage; *last_talk* is when someone last said something to Reachy."""
        if self._clock() - last_talk < AFTER_TALK_S:
            return
        found = self._next()
        if found is None:
            return
        text, turn = found
        if await read_aloud(text):
            self._heard(turn)
            return
        with self._lock:
            self._failures += 1
            if self._failures >= MAX_FAILURES:  # the voice server is gone, or nobody wants to hear it
                self.reading = False
                logger.warning("Reading stopped: %d passages in a row weren't heard to the end", self._failures)

    def _watch_touch(self) -> None:
        """Stop when an antenna is held away from where it was told to be."""
        turn_off = 0
        while True:
            with self._lock:
                if not self.reading or self._antennas is None:
                    self._watching = False
                    return
            time.sleep(0.1)
            try:
                present, told = self._antennas()
                far = max(abs(float(present[i]) - float(told[i])) for i in (0, 1)) >= TOUCH_RAD
            except Exception:  # noqa: BLE001 - one bad reading
                continue
            turn_off = turn_off + 1 if far else 0
            if turn_off >= TOUCH_POLLS:
                logger.info("Reading stopped: an antenna was touched")
                self.stop()
                self.on_touch()

    def on_touch(self) -> None:
        """Cut the voice short (the conversation sets this)."""
