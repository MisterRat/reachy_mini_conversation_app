"""The household: calendar, news, messages, briefing, follow-ups, who may do what (local-first fork)."""

import json
import time
import asyncio
import threading
from typing import Any
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from http.server import HTTPServer, BaseHTTPRequestHandler
from unittest.mock import MagicMock
from collections.abc import Iterator

import numpy as np
import pytest

from reachy_mini_conversation_app import ics, feeds, household
from reachy_mini_conversation_app.faces import Person, FaceWatcher, PeopleStore
from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.assistant import Announcer
from reachy_mini_conversation_app.tools.news import News
from reachy_mini_conversation_app.tools.briefing import Briefing
from reachy_mini_conversation_app.tools.messages import Messages
from reachy_mini_conversation_app.tools.follow_up import FollowUp
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies, dispatch_tool_call
from reachy_mini_conversation_app.tools.read_calendar import ReadCalendar


PARIS = ZoneInfo("Europe/Paris")


def calendar(*events: str) -> str:
    """Make a calendar file of these events."""
    body = "".join(
        f"BEGIN:VEVENT\r\n{e.strip().replace(chr(10), chr(13) + chr(10))}\r\nEND:VEVENT\r\n" for e in events
    )
    return f"BEGIN:VCALENDAR\r\nVERSION:2.0\r\n{body}END:VCALENDAR\r\n"


def read(text: str, start: str, days: int = 1, zone: ZoneInfo = PARIS) -> list[tuple[str, str]]:
    """Return [(start, title)] for some days."""
    after = datetime.fromisoformat(start).replace(tzinfo=zone)
    return [(f"{e.start:%m-%d %H:%M}", e.title) for e in ics.read(text, after, after + timedelta(days=days))]


# ---------------------------------------------------------------- calendars


def test_times_in_every_form() -> None:
    """UTC, a named zone, Windows' name for one, no zone, all day, and folded or escaped text."""
    text = calendar(
        "UID:1\nDTSTART:20261224T080000Z\nDTEND:20261224T090000Z\nSUMMARY:Utc",
        "UID:2\nDTSTART;TZID=America/New_York:20261224T080000\nDURATION:PT1H\nSUMMARY:New York",
        'UID:3\nDTSTART;TZID="W. Europe Standard Time":20261224T080000\nSUMMARY:Outlook',
        "UID:4\nDTSTART:20261224T073000\nSUMMARY:Floating",
        "UID:5\nDTSTART;VALUE=DATE:20261224\nDTEND;VALUE=DATE:20261226\nSUMMARY:Holiday\\, two\n  days\\nlong",
        "UID:6\nDTSTART:20261225T080000Z\nSUMMARY:Tomorrow",
        "UID:7\nDTSTART:20201224T080000Z\nSUMMARY:Long ago",
    )
    assert read(text, "2026-12-24") == [
        ("12-24 00:00", "Holiday, two days long"),
        ("12-24 07:30", "Floating"),
        ("12-24 08:00", "Outlook"),
        ("12-24 09:00", "Utc"),
        ("12-24 14:00", "New York"),
    ]
    assert [t for _w, t in read(text, "2026-12-25")] == ["Holiday, two days long", "Tomorrow"]


def test_repeats_with_exceptions_keep_their_clock_time() -> None:
    """A weekly event stays at nine through the clock change; one is skipped, one moved, one called off."""
    text = calendar(
        "UID:a\nDTSTART;TZID=Europe/Paris:20261005T090000\nDURATION:PT30M\nRRULE:FREQ=WEEKLY;BYDAY=MO\n"
        "EXDATE;TZID=Europe/Paris:20261019T090000\nSUMMARY:Standup",
        "UID:a\nRECURRENCE-ID;TZID=Europe/Paris:20261026T090000\nDTSTART;TZID=Europe/Paris:20261027T110000\n"
        "SUMMARY:Standup, moved",
        "UID:a\nRECURRENCE-ID;TZID=Europe/Paris:20261102T090000\nDTSTART;TZID=Europe/Paris:20261102T090000\n"
        "STATUS:CANCELLED\nSUMMARY:Standup",
    )
    assert read(text, "2026-10-12", 31) == [
        ("10-12 09:00", "Standup"),
        ("10-27 11:00", "Standup, moved"),
        ("11-09 09:00", "Standup"),
    ]


def test_an_end_date_counts_the_last_day() -> None:
    """UNTIL in UTC, or as a bare date, includes that day's event."""
    for until in ("20261225T080000Z", "20261225"):
        text = calendar(f"UID:a\nDTSTART;TZID=Europe/Paris:20261223T090000\nRRULE:FREQ=DAILY;UNTIL={until}\nSUMMARY:x")
        assert [w for w, _t in read(text, "2026-12-23", 9)] == ["12-23 09:00", "12-24 09:00", "12-25 09:00"]


def test_one_bad_event_doesnt_hide_the_others() -> None:
    """Nonsense is skipped; an alarm inside an event isn't the event; a page that isn't a calendar is refused."""
    text = calendar(
        "UID:1\nDTSTART:nonsense\nSUMMARY:Bad",
        "UID:2\nDTSTART:20261224T080000Z\nBEGIN:VALARM\nSUMMARY:Alarm\nEND:VALARM\nSUMMARY:Good",
        "UID:3\nDTSTART:20261224T100000Z\nRRULE:FREQ=SECONDLY\nSUMMARY:Odd repeat",
    )
    assert [t for _w, t in read(text, "2026-12-24")] == ["Good", "Odd repeat"]
    with pytest.raises(ValueError):
        read("<html>Sign in</html>", "2026-12-24")


# ---------------------------------------------------------------- a small web server

RSS = """<?xml version="1.0" encoding="UTF-8"?><rss><channel><title>Village News</title>
<item><title>Bridge &amp;amp; road open</title><description>&lt;p&gt;At &lt;b&gt;last&lt;/b&gt;.&lt;/p&gt;</description>
<pubDate>Wed, 23 Dec 2026 08:00:00 GMT</pubDate></item>
<item><title>Newer story</title><pubDate>Thu, 24 Dec 2026 08:00:00 GMT</pubDate></item></channel></rss>"""
ATOM = """<feed xmlns="http://www.w3.org/2005/Atom"><title>Stars</title><entry><title type="html">Comet</title>
<updated>2026-12-24T07:00:00Z</updated><summary>Look up</summary></entry></feed>"""


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, dict[str, str]]]:
    """Serve pages from a dict."""
    pages: dict[str, str] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - the standard library's name
            page = pages.get(self.path)
            if page is not None and page.startswith("->"):
                self.send_response(302)
                self.send_header("Location", page[2:])
                self.end_headers()
                return
            self.send_response(404 if page is None else 200)
            self.end_headers()
            self.wfile.write((page or "").encode())

        def log_message(self, *_args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(feeds, "_cache", {})
    yield f"http://127.0.0.1:{server.server_port}", pages
    server.shutdown()


def test_news(web: tuple[str, dict[str, str]], monkeypatch: pytest.MonkeyPatch) -> None:
    """RSS and Atom take turns, newest first, as plain words; a broken feed is only mentioned."""
    base, pages = web
    pages.update({"/rss": RSS, "/atom": ATOM, "/bomb": '<!DOCTYPE x [<!ENTITY a "b">]><rss/>', "/page": "<p>hello"})
    monkeypatch.setenv(
        feeds.NEWS_FEEDS_ENV, " ".join(f"{base}{p}" for p in ("/rss", "/atom", "/bomb", "/page", "/no"))
    )
    got = asyncio.run(News()(MagicMock()))
    assert [(s["title"], s["from"]) for s in got["stories"]] == [
        ("Newer story", "Village News"),
        ("Comet", "Stars"),
        ("Bridge & road open", "Village News"),
    ]
    assert got["stories"][2]["summary"] == "At last ."
    assert len(got["could_not_read"]) == 3
    assert [s["title"] for s in asyncio.run(News()(MagicMock(), topic="comet"))["stories"]] == ["Comet"]


def test_a_link_never_leaves_the_web_and_is_never_told(
    web: tuple[str, dict[str, str]], caplog: pytest.LogCaptureFixture
) -> None:
    """A redirect to a file is refused, and neither logs nor errors hold the secret address."""
    base, pages = web
    pages["/secret-abc"] = "->file:///etc/passwd"
    caplog.set_level("DEBUG")
    links = [{"name": "Home", "url": f"{base}/secret-abc"}, {"name": "", "url": f"{base}/secret-gone"}]
    now = datetime.now(PARIS)
    events, problems = feeds.calendar_events(links, now, now + timedelta(days=1))
    assert events == [] and len(problems) == 2 and "404" in problems[1]
    assert "secret" not in caplog.text + str(problems)
    with pytest.raises(feeds.FeedError):
        feeds.fetch("file:///etc/passwd")


# ---------------------------------------------------------------- people


class World:
    """People Reachy knows, and who is in view."""

    def __init__(self, folder: Path) -> None:
        """Know Ana (household) and Bob (a guest)."""
        self.store = PeopleStore(folder / "faces" / "people.json")
        self.ana = self.store.add("Ana", [], [])
        self.store.edit(self.ana.id, lambda p: setattr(p, "household", True))
        self.bob = self.store.add("Bob", [], [])
        self.faces = MagicMock(store=self.store, current=self.ana, stranger_near=False, error=None)
        self.deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
        self.deps.faces = self.faces

    def call(self, tool: Any, **kwargs: Any) -> dict[str, Any]:
        """Use a tool."""
        return dict(asyncio.run(tool()(self.deps, **kwargs)))

    def remark(self, may_start: bool = True) -> Any:
        """Ask what Reachy would bring up."""
        return asyncio.run(household.next_remark(self.deps, lambda: may_start))


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    """Give a world with face recognition on and nothing else set up."""
    monkeypatch.setattr(config, "FACES_ENABLED", True)
    monkeypatch.setattr(config, "INSTANCE_PATH", tmp_path)
    monkeypatch.setattr(household, "_expired_at", 0.0)
    monkeypatch.setattr(household, "_own_at", float("-inf"))
    monkeypatch.setattr(household, "agenda_supported", lambda: False)
    for name in (household.HOUSEHOLD_ONLY_ENV, household.BRIEFING_ENV, household.FOLLOW_UPS_ENV, feeds.NEWS_FEEDS_ENV):
        monkeypatch.delenv(name, raising=False)
    return World(tmp_path)


def test_only_what_is_set_up_is_offered(world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Messages come with face recognition; everything else when switched on."""
    assert household.offered_tools() == ["messages"]
    monkeypatch.setattr(config, "FACES_ENABLED", False)
    monkeypatch.setenv(household.FOLLOW_UPS_ENV, "true")
    assert household.offered_tools() == []
    monkeypatch.setattr(config, "FACES_ENABLED", True)
    monkeypatch.setenv(household.BRIEFING_ENV, "true")
    monkeypatch.setenv(feeds.NEWS_FEEDS_ENV, "https://example.org/rss")
    (tmp_path / "calendar.json").write_text(json.dumps({"links": [{"name": "", "url": "https://example.org/a.ics"}]}))
    assert set(household.offered_tools()) == set(household.TOOLS)


def test_a_message_waits_for_its_person(world: World) -> None:
    """Ana leaves Bob a message: Bob gets it when he comes, Ana doesn't, and then it is gone from the file."""
    assert world.call(Messages, action="leave", to="bob", text="The parcel came")["ok"]
    assert "error" in world.call(Messages, action="leave", to="Zoe", text="Hi")
    assert "error" in world.call(Messages, action="leave", to="Ana", text="for myself, now")
    assert world.call(Messages, action="waiting") == {"waiting": {"Bob": 1}}
    assert world.remark() is None
    world.faces.current = world.bob
    text, heard = world.remark(may_start=False)  # asked for by someone: also when Reachy may not speak first
    assert "The parcel came" in text and "Ana" in text
    assert "parcel" in world.store.path.read_text()  # talked over: it is said again
    heard()
    assert world.remark() is None
    assert "parcel" not in world.store.path.read_text()


def test_a_message_isnt_said_in_front_of_a_stranger(world: World) -> None:
    """Then Reachy says once that there is one, and gives it when asked."""
    world.call(Messages, action="leave", to="Bob", text="The surprise is in the shed")
    world.faces.current, world.faces.stranger_near = world.bob, True
    text, heard = world.remark()
    assert "shed" not in text
    heard()
    assert world.remark() is None
    assert world.call(Messages, action="read")["messages"] == [{"from": "Ana", "text": "The surprise is in the shed"}]
    assert world.bob.messages == []


def test_a_message_can_wait_for_a_time_and_be_taken_back(world: World) -> None:
    """Not before six; only who left it can take it back."""
    later = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%dT18:00")
    assert world.call(Messages, action="leave", to="Bob", text="Dinner", not_before=later)["ok"]
    world.faces.current = world.bob
    assert world.remark() is None
    assert world.call(Messages, action="take_back", to="Bob")["deleted"] == 0
    world.faces.current = world.ana
    assert world.call(Messages, action="take_back", to="Bob")["deleted"] == 1


def test_old_messages_are_deleted_and_the_sender_told(world: World) -> None:
    """After 30 days."""
    world.call(Messages, action="leave", to="Bob", text="Never seen")
    household.expire(world.store, time.time() + 29 * 86400)
    assert world.bob.messages
    household.expire(world.store, time.time() + 31 * 86400)
    assert world.bob.messages == [] and "Bob" in world.ana.messages[0]["text"]
    household.expire(world.store, time.time() + 62 * 86400)
    assert world.ana.messages == []


def test_everything_about_people_survives_a_restart(world: World) -> None:
    """The file is read back whole; an older file without the new parts too."""
    world.call(Messages, action="leave", to="Bob", text="Hi")
    world.call(FollowUp, about="the trip", ask_on="2020-01-01")
    again = PeopleStore(world.store.path)
    assert [p.__dict__ for p in again.all()] == [p.__dict__ for p in world.store.all()]
    assert "announced" not in again.get(world.bob.id).public()["messages"][0]  # type: ignore[union-attr]
    old = {"people": [{"id": "1", "name": "Old", "details": [], "faceprints": []}]}
    world.store.path.write_text(json.dumps(old))
    person = PeopleStore(world.store.path).get("1")
    assert person is not None and not person.household and person.messages == []


@pytest.mark.parametrize(
    ("who", "stranger", "only", "allowed"),
    [
        ("ana", False, None, True),
        ("ana", True, None, False),
        ("bob", False, None, False),
        (None, False, None, False),
        ("bob", False, "", True),
        ("bob", True, "", False),
    ],
)
def test_who_may_hear_the_calendar(
    world: World, monkeypatch: pytest.MonkeyPatch, who: str | None, stranger: bool, only: str | None, allowed: bool
) -> None:
    """The household by default; and never in front of a stranger, whatever is chosen."""
    if only is not None:
        monkeypatch.setenv(household.HOUSEHOLD_ONLY_ENV, only)
    world.faces.current = getattr(world, who) if who else None
    world.faces.stranger_near = stranger
    assert (household.tool_refusal("read_calendar", {}, world.deps) is None) is allowed


def test_refusals_fail_closed(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """No working camera means no calendar; anyone may stop an alarm; without face recognition all may ask."""
    monkeypatch.setenv(household.HOUSEHOLD_ONLY_ENV, "calendar,timers")
    world.deps.faces = None
    assert household.tool_refusal("read_calendar", {}, world.deps)
    assert household.tool_refusal("timers", {"action": "set"}, world.deps)
    assert household.tool_refusal("timers", {"action": "stop"}, world.deps) is None
    assert household.tool_refusal("lists", {"action": "add"}, world.deps) is None
    monkeypatch.setattr(config, "FACES_ENABLED", False)
    assert household.tool_refusal("read_calendar", {}, world.deps) is None


def test_the_check_sits_before_every_tool(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """A refused tool isn't run."""
    ran = MagicMock()
    # (other tests reload that module: change the one this function came from)
    monkeypatch.setitem(dispatch_tool_call.__globals__, "get_tools", lambda: {"read_calendar": ran})
    world.faces.current = world.bob
    assert "household" in asyncio.run(dispatch_tool_call("read_calendar", "{}", world.deps))["error"]
    ran.assert_not_called()


def test_calendar_tool(world: World, web: tuple[str, dict[str, str]], tmp_path: Path) -> None:
    """A day, or a search a year ahead."""
    base, pages = web
    soon = datetime.now() + timedelta(days=40)
    pages["/c"] = calendar(f"UID:1\nDTSTART:{soon:%Y%m%d}T100000\nSUMMARY:Dentist\nLOCATION:Main street")
    (tmp_path / "calendar.json").write_text(json.dumps({"links": [{"name": "Home", "url": base + "/c"}]}))
    assert world.call(ReadCalendar)["events"] == []
    found = world.call(ReadCalendar, about="dentist")["events"]
    assert [e["what"] for e in found] == ["Dentist"] and found[0]["where"] == "Main street"
    assert world.call(ReadCalendar, day=f"{soon:%Y-%m-%d}")["events"] == found
    assert "error" in world.call(ReadCalendar, day="someday")


class Morning(datetime):
    """A clock that says eight in the morning."""

    hour_now = 8

    @classmethod
    def now(cls, tz: Any = None) -> "Morning":  # type: ignore[override]
        """Return today at the chosen hour."""
        return cls.combine(datetime.now(tz).date(), datetime.min.time().replace(hour=cls.hour_now), tz)


def test_the_briefing_comes_once_a_morning(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """To the household, in the morning, when Reachy may speak first; not again after it was heard or asked for."""
    monkeypatch.setenv(household.BRIEFING_ENV, "true")
    monkeypatch.setattr(household, "datetime", Morning)

    async def facts(_deps: Any) -> dict[str, Any]:
        return {"now": "Thursday", "weather": "snow"}

    monkeypatch.setattr(household, "briefing_facts", facts)
    monkeypatch.setattr("reachy_mini_conversation_app.tools.briefing.briefing_facts", facts)
    assert world.remark(may_start=False) is None
    monkeypatch.setattr(Morning, "hour_now", 14)
    assert world.remark() is None
    monkeypatch.setattr(Morning, "hour_now", 8)
    text, heard = world.remark()
    assert "snow" in text
    heard()
    monkeypatch.setenv(household.FOLLOW_UPS_ENV, "true")
    world.store.edit(world.ana.id, lambda p: p.topics.append({"id": "t", "text": "x", "ask_on": "2020", "created": 0}))
    assert world.remark() is None  # not two remarks of its own right after each other
    monkeypatch.setattr(household, "_own_at", float("-inf"))
    assert "x" in world.remark()[0]
    monkeypatch.delenv(household.FOLLOW_UPS_ENV)
    assert world.remark() is None  # briefed already
    world.faces.current = world.bob
    assert world.remark() is None  # a guest
    world.store.edit(world.bob.id, lambda p: setattr(p, "household", True))
    world.call(Briefing)
    assert world.remark() is None  # he asked for it


def test_briefing_leaves_the_calendar_out_for_a_guest(world: World, tmp_path: Path) -> None:
    """The rest is still told."""
    (tmp_path / "calendar.json").write_text(json.dumps({"links": [{"name": "", "url": "http://127.0.0.1:9/x"}]}))
    world.faces.current = world.bob
    facts = asyncio.run(household.briefing_facts(world.deps))
    assert "calendar_today" not in facts and "Not said" in facts["calendar"]
    world.faces.current = world.ana
    facts = asyncio.run(household.briefing_facts(world.deps))
    assert facts["calendar_today"] == [] and facts["calendar_problems"]


def test_follow_up(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Asked after the day, once, one a day, not in front of a stranger, and only while switched on."""
    for about in ("job interview", "the trip"):
        assert world.call(FollowUp, about=about, ask_on="2020-01-01")["ok"]
    assert world.remark() is None
    for topic in world.ana.topics:
        topic["ask_on"] = "2020-01-01"
    assert world.remark() is None  # switched off
    monkeypatch.setenv(household.FOLLOW_UPS_ENV, "true")
    world.faces.stranger_near = True
    assert world.remark() is None
    world.faces.stranger_near = False
    text, heard = world.remark()
    assert "job interview" in text
    heard()
    assert [t["text"] for t in world.ana.topics] == ["the trip"]
    assert world.remark() is None


def test_announcer_says_a_remark_after_what_rings() -> None:
    """Something that rings goes first; a remark that was talked over is tried again later."""
    said: list[str] = []
    heard: list[bool] = []
    now = [100.0]
    agenda: dict[str, Any] = {"items": [{"id": "1", "kind": "timer", "label": "", "state": "ringing", "told": False}]}
    ok = [True]

    async def speak(text: str) -> bool:
        said.append(text)
        return ok[0]

    async def remark(may_start: Any) -> Any:
        return f"remark {may_start()}", lambda: heard.append(True)

    announcer = Announcer(
        lambda: agenda,
        lambda _i: agenda["items"].clear(),
        lambda _g: True,
        speak,
        lambda: True,
        lambda: now[0],
        remark,
    )
    announcer.last_talk = 95.0
    asyncio.run(announcer.step())
    assert "timer" in said[0]
    ok[0] = False
    asyncio.run(announcer.step())
    asyncio.run(announcer.step())
    assert said[1:] == ["remark False"] and not heard  # talked with a moment ago: nothing of its own
    now[0] += 30
    ok[0] = True
    asyncio.run(announcer.step())
    assert said[2:] == ["remark True"] and heard


def test_a_stranger_behind_someone_known_is_noticed(tmp_path: Path) -> None:
    """Also a face too small to recognise; and it wears off."""
    now = [0.0]
    store = PeopleStore(tmp_path / "people.json")
    prints = np.eye(128, dtype=np.float32)
    store.add("Ana", [], [prints[0]])
    store.add("Bob", [], [prints[1]])
    watcher = FaceWatcher(MagicMock(), store, lambda: None, lambda _t: None, clock=lambda: now[0])
    near, far, tiny = (0.0, 0.0, 200.0, 200.0), (300.0, 0.0, 90.0, 90.0), (500.0, 0.0, 20.0, 20.0)
    for _ in range(3):
        watcher.seen_by_studio([(far, prints[1]), (near, prints[0])])
        now[0] += 3
    assert isinstance(watcher.current, Person) and watcher.current.name == "Ana" and not watcher.stranger_near
    watcher.seen_by_studio([(near, prints[0]), (far, prints[2])])
    assert watcher.stranger_near and watcher.current.name == "Ana"
    now[0] += 11
    watcher.seen_by_studio([(near, prints[0])])
    assert not watcher.stranger_near
    watcher.seen_by_studio([(near, prints[0]), (tiny, prints[1])])
    assert watcher.stranger_near
