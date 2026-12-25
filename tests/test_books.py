"""Reading books aloud (local-first fork)."""

import json
import time
import asyncio
import threading
from typing import Any
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from reachy_mini_conversation_app.books import AFTER_TALK_S, Reader, Library, books_ready
from reachy_mini_conversation_app.assistant import Announcer
from reachy_mini_conversation_app.tools.read_book import ReadBook
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies


ISLAND, SEA = "0123456789abcdef", "fedcba9876543210"


class Room:
    """A robot with two books, and what was said aloud."""

    def __init__(self, folder: Path) -> None:
        """Put the books in place."""
        self.folder = folder
        (folder / "books").mkdir()
        for book_id, title, author in ((ISLAND, "The Island", "A. Writer"), (SEA, "The Sea", "B. Writer")):
            chapters = [
                {"title": "One", "passages": [f"{title} 1.{n}" for n in range(1, 5)]},
                {"title": "Two", "passages": [f"{title} 2.{n}" for n in range(1, 3)]},
            ]
            book = {"title": title, "author": author, "chapters": chapters}
            (folder / "books" / f"{book_id}.json").write_text(json.dumps(book))
        self.now = 1000.0
        self.talked = 0.0
        self.said: list[str] = []
        self.heard = True
        self.reader = Reader(folder, clock=lambda: self.now)
        self.deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), reader=self.reader)

    def tool(self, action: str, **kwargs: Any) -> dict[str, Any]:
        """Use the tool."""
        return dict(asyncio.run(ReadBook()(self.deps, action=action, **kwargs)))

    def listen(self, passages: int = 1) -> list[str]:
        """Let Reachy read, and return what it said."""

        async def aloud(text: str) -> bool:
            self.said.append(text)
            return self.heard

        self.said = []
        for _ in range(passages):
            asyncio.run(self.reader.step(aloud, self.talked))
        return self.said


@pytest.fixture
def room(tmp_path: Path) -> Room:
    """Give a room with two books."""
    return Room(tmp_path)


def test_a_book_is_read_to_its_end(room: Room) -> None:
    """Every passage once, chapter titles said, then it stops, and starts over next time."""
    assert room.tool("start", book="island")["title"] == "The Island"
    assert room.listen(9) == [
        "One. The Island 1.1",
        "The Island 1.2",
        "The Island 1.3",
        "The Island 1.4",
        "Two. The Island 2.1",
        "The Island 2.2",
    ]
    assert not room.reader.reading
    room.tool("start")
    assert room.listen() == ["One. The Island 1.1"]


def test_the_place_is_kept(room: Room) -> None:
    """Also over a restart; "my book" is the last one read; each book has its own place."""
    room.tool("start", book="island")
    room.listen(2)
    room.tool("start", book="sea")
    room.listen(1)
    room.reader = room.deps.reader = Reader(room.folder, clock=lambda: room.now)
    assert room.listen() == []
    assert room.tool("start")["title"] == "The Sea"
    assert room.listen() == ["The Sea 1.2"]
    room.tool("start", book="island")
    assert room.listen() == ["The Island 1.3"]
    room.tool("start", book="island", from_start=True)
    assert room.listen() == ["One. The Island 1.1"]


def test_moving_about(room: Room) -> None:
    """Back and forward cross chapters and stop at the ends; a chapter by its number."""
    room.tool("start", book="island")
    assert room.tool("chapter", chapter=2)["chapter"] == 2
    room.tool("back")
    assert room.listen() == ["The Island 1.2"]
    room.tool("back", pages=50)
    assert room.listen() == ["One. The Island 1.1"]
    room.tool("forward", pages=50)
    assert room.listen() == ["The Island 2.2"]
    assert room.tool("chapter", chapter=99)["chapter"] == 2
    assert "error" in room.tool("chapter", chapter="last")


def test_it_waits_for_people_and_stops(room: Room) -> None:
    """Someone talking pauses it; a passage talked over is read again; stop and the sleep timer end it."""
    room.tool("start", book="island", minutes=20)
    room.talked = room.now - 1
    assert room.listen() == []
    room.now += AFTER_TALK_S
    room.heard = False
    room.listen()
    room.heard = True
    assert room.listen() == ["One. The Island 1.1"]
    room.now += 21 * 60
    assert room.listen() == [] and not room.reader.reading
    room.tool("start")
    assert "Stopped" in room.tool("stop")["result"] and room.listen() == []


def test_it_gives_up_when_nothing_is_heard(room: Room) -> None:
    """A voice server that is gone: three tries, the place is kept."""
    room.tool("start", book="island")
    room.heard = False
    assert len(room.listen(10)) == 3
    room.heard = True
    room.tool("start")
    assert room.listen() == ["One. The Island 1.1"]


def test_books_that_match_or_are_gone(room: Room) -> None:
    """Asks when several match; a deleted book ends the reading; a damaged one isn't listed."""
    assert room.tool("start", book="writer")["books"] == ["The Island", "The Sea"]
    assert "no such book" in room.tool("start", book="mountain")["error"]
    (room.folder / "books" / "00000000.json").write_text("{")
    (room.folder / "books" / "11111111.json").write_text('{"title": "Empty", "chapters": []}')
    assert len(room.tool("books")["books"]) == 2
    room.tool("start", book="island")
    (room.folder / "books" / f"{ISLAND}.json").unlink()
    room.reader.library = Library(room.folder)
    assert room.listen() == [] and not room.reader.reading
    assert Library(room.folder).open("../../settings") is None


def test_offered_only_with_a_book_and_the_built_in_voice(room: Room, tmp_path: Path) -> None:
    """Another voice server can't read word for word."""
    assert not books_ready(tmp_path)
    (tmp_path / "voice_bridge.json").write_text('{"enabled": true}')
    assert books_ready(tmp_path) and not books_ready(tmp_path / "books") and not books_ready(None)


def test_a_hand_on_an_antenna_stops_it(room: Room) -> None:
    """The antennas' own swaying doesn't."""
    present = [0.1, -0.1]
    stopped: list[bool] = []
    room.reader = Reader(room.folder, lambda: (present, (0.2, -0.2)))
    room.reader.on_touch = lambda: stopped.append(True)  # type: ignore[method-assign]
    room.reader.start(ISLAND)
    time.sleep(0.6)
    assert room.reader.reading
    present[0] = 0.9
    time.sleep(0.8)
    assert not room.reader.reading and stopped == [True]


def test_what_rings_goes_before_the_book() -> None:
    """And a book isn't read on while a message is being given."""
    read: list[float] = []
    remarks: list[Any] = [("message", lambda: None)]

    async def remark(_may: Any) -> Any:
        return remarks.pop() if remarks else None

    async def read_on(last_talk: float) -> None:
        read.append(last_talk)

    async def speak(_text: str) -> bool:
        return True

    announcer = Announcer(
        lambda: {"items": []}, lambda _i: None, lambda _g: True, speak, lambda: True, remark=remark, read_on=read_on
    )
    asyncio.run(announcer.step())
    assert read == []
    asyncio.run(announcer.step())
    assert len(read) == 1


def test_one_watcher_however_often_it_starts(room: Room) -> None:
    """Starting again while it reads doesn't leave a second one watching the antennas."""
    reader = Reader(room.folder, lambda: ((0, 0), (0, 0)))

    def watching() -> int:
        return sum(t.name == "book-touch" for t in threading.enumerate())

    for _ in range(4):
        reader.start(ISLAND)
    assert watching() == 1
    reader.stop()
    reader.start(SEA)
    assert watching() == 1
    reader.stop()
    time.sleep(0.4)
    assert watching() == 0
