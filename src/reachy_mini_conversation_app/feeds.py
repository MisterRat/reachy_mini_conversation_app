"""The household's calendar links and news feeds (local-first fork): read when needed, never kept.

* Calendars: ``calendar.json`` in the app's folder holds the links, which are
  secrets (whoever has one can read the calendar), so the file is readable by
  the app only and a link is never logged or said. Events are read live and
  held in memory for a few minutes.
* News: ``REACHY_MINI_NEWS_FEEDS`` holds the addresses of RSS or Atom feeds,
  separated by spaces.
"""

from __future__ import annotations
import os
import re
import html
import json
import time
import logging
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any
from pathlib import Path
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit
from concurrent.futures import ThreadPoolExecutor

from reachy_mini_conversation_app import ics


logger = logging.getLogger(__name__)

CALENDAR_FILE = "calendar.json"
NEWS_FEEDS_ENV = "REACHY_MINI_NEWS_FEEDS"
TIMEOUT_S = 10.0
MAX_BYTES = 20_000_000
KEEP_S = 300.0  # in memory only
MAX_FEEDS = 10


class FeedError(RuntimeError):
    """Something that couldn't be read; the message holds no address."""


_cache: dict[str, tuple[float, str]] = {}
_cache_lock = threading.Lock()


def _address(url: str) -> str:
    url = url.strip()
    if url.lower().startswith("webcal://"):
        url = "https://" + url[len("webcal://") :]
    if urlsplit(url).scheme not in {"http", "https"}:
        raise FeedError("the address must start with https:// (or http:// or webcal://)")
    return url


class _WebOnly(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to another web address."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        """Refuse anything that isn't http(s)."""
        if urlsplit(newurl).scheme not in {"http", "https"}:
            raise FeedError("the server sent us somewhere odd")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _declared(data: bytes) -> str:
    """Return the encoding an XML file names in its first line."""
    m = re.match(rb"""\s*<\?xml[^>]*encoding=["']([\w.-]+)["']""", data[:300])
    return m[1].decode("ascii") if m else "utf-8"


def fetch(url: str) -> str:
    """Return what is at *url* (urllib, not httpx: that logs every address, and a calendar link is a secret)."""
    now = time.monotonic()
    with _cache_lock:
        for old in [k for k, (at, _t) in _cache.items() if now - at > KEEP_S]:
            del _cache[old]
        if url in _cache:
            return _cache[url][1]
    opener = urllib.request.build_opener(_WebOnly)
    request = urllib.request.Request(_address(url), headers={"User-Agent": "Reachy", "Accept": "*/*"})
    try:
        with opener.open(request, timeout=TIMEOUT_S) as answer:
            data: bytes = answer.read(MAX_BYTES + 1)
            charset: str = answer.headers.get_content_charset() or _declared(data)
    except urllib.error.HTTPError as exc:
        raise FeedError(f"the server refused (HTTP {exc.code})") from None
    except (OSError, ValueError):
        raise FeedError("the server didn't answer") from None
    if len(data) > MAX_BYTES:
        raise FeedError("it is too large")
    try:
        text = data.decode(charset, "replace")
    except LookupError:
        text = data.decode("utf-8", "replace")
    with _cache_lock:
        _cache[url] = (now, text)
    return text


# ---------------------------------------------------------------- calendars


def calendar_links(instance_path: str | Path | None) -> list[dict[str, str]]:
    """Return the calendars: [{"name", "url"}]."""
    if instance_path is None:
        return []
    try:
        raw = json.loads((Path(instance_path).expanduser() / CALENDAR_FILE).read_text(encoding="utf-8"))["links"]
        return [{"name": str(e.get("name") or ""), "url": str(e["url"])} for e in raw if e.get("url")]
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        logger.warning("The calendar links can't be read")
        return []


def calendar_events(
    links: list[dict[str, str]], after: datetime, before: datetime
) -> tuple[list[tuple[str, ics.Event]], list[str]]:
    """Return ([(calendar's name, event)] soonest first, [what couldn't be read])."""

    def one(link: dict[str, str]) -> tuple[list[tuple[str, ics.Event]], str | None]:
        name = link["name"] or "the calendar"
        try:
            return [(link["name"], e) for e in ics.read(fetch(link["url"]), after, before)], None
        except FeedError as exc:
            return [], f"{name}: {exc}"
        except ValueError:
            return [], f"{name}: that link isn't a calendar"

    if not links:
        return [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(one, links))
    events = [e for found, _problem in got for e in found]
    return sorted(events, key=lambda e: (e[1].start, not e[1].all_day)), [p for _f, p in got if p]


def say_event(event: ics.Event, name: str = "") -> dict[str, str]:
    """Put an event in words the AI can repeat."""
    day = f"{event.start:%A %d %B}"
    if event.all_day:
        when = f"{day}, all day"
    elif event.end > event.start:
        until = f"{event.end:%H:%M}" if event.end.date() == event.start.date() else f"{event.end:%A %H:%M}"
        when = f"{day}, {event.start:%H:%M} to {until}"
    else:
        when = f"{day}, {event.start:%H:%M}"
    said = {"when": when, "what": event.title}
    if event.place:
        said["where"] = event.place
    if name:
        said["calendar"] = name
    return said


# ---------------------------------------------------------------- news


def news_feeds() -> list[str]:
    """Return the news feeds' addresses."""
    return os.environ.get(NEWS_FEEDS_ENV, "").split()[:MAX_FEEDS]


def _plain(text: str | None, limit: int) -> str:
    without_tags = re.sub(r"<[^>]*>", " ", html.unescape(text or ""))
    words = " ".join(html.unescape(without_tags).split())
    return words if len(words) <= limit else words[:limit].rsplit(" ", 1)[0] + "…"


def _when(text: str) -> datetime | None:
    for read in (parsedate_to_datetime, datetime.fromisoformat):
        try:
            when = read(text.strip())
        except (ValueError, TypeError, IndexError):
            continue
        return when if when.tzinfo else when.replace(tzinfo=UTC)
    return None


def parse_news(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Return (the feed's name, its stories) from RSS or Atom."""
    if "<!ENTITY" in text[:100_000]:
        raise FeedError("it isn't a plain news feed")  # an entity can be made to blow up in memory
    try:
        root = ET.fromstring(re.sub(r"^\s*<\?xml[^>]*\?>", "", text.lstrip("\ufeff")))
    except ET.ParseError:
        raise FeedError("it isn't a news feed") from None
    for element in root.iter():
        element.tag = str(element.tag).rsplit("}", 1)[-1]
    channel = root.find("channel")
    name = _plain((channel if channel is not None else root).findtext("title"), 60)
    stories = []
    for item in [*root.iter("item"), *root.iter("entry")]:
        title = _plain("".join(t.itertext()) if (t := item.find("title")) is not None else "", 200)
        if not title:
            continue
        summary = next((item.findtext(t) for t in ("description", "summary", "content") if item.findtext(t)), "")
        date = next((item.findtext(t) for t in ("pubDate", "published", "updated", "date") if item.findtext(t)), "")
        stories.append({"title": title, "summary": _plain(summary, 300), "at": _when(date or "")})
    if not stories and root.tag not in {"rss", "feed", "RDF"}:
        raise FeedError("it isn't a news feed")
    return name, stories


def _mentions(text: str, places: list[str]) -> bool:
    return any(re.search(rf"\b{re.escape(p)}\b", text, re.IGNORECASE) for p in places)


def news(feeds: list[str], topic: str = "", limit: int = 8, home: str = "") -> tuple[list[dict[str, str]], list[str]]:
    """Return the latest stories, taking turns between the feeds, and what couldn't be read.

    With *home* ("Springfield, Illinois, United States"), stories that name a part of it come first.
    """
    places = [p.strip() for p in home.split(",") if len(p.strip()) > 2]

    def one(url: str) -> tuple[list[dict[str, str]], str | None]:
        try:
            name, stories = parse_news(fetch(url))
        except FeedError as exc:
            return [], f"{urlsplit(url).hostname or 'a feed'}: {exc}"
        oldest = datetime.min.replace(tzinfo=UTC)
        stories.sort(key=lambda s: s["at"] or oldest, reverse=True)
        stories.sort(key=lambda s: not _mentions(f"{s['title']} {s['summary']}", places))  # keeps newest first
        words = topic.casefold().split()
        said = []
        for s in stories:
            if words and not any(w in f"{s['title']} {s['summary']}".casefold() for w in words):
                continue
            story = {"title": s["title"], "summary": s["summary"], "from": name or urlsplit(url).hostname or ""}
            if s["at"]:
                story["published"] = f"{s['at'].astimezone():%A %d %B, %H:%M}"
            said.append(story)
        return said, None

    if not feeds:
        return [], []
    with ThreadPoolExecutor(max_workers=5) as pool:
        got = list(pool.map(one, feeds))
    chosen: list[dict[str, str]] = []
    seen: set[str] = set()
    for rank in range(limit):
        for stories, _problem in got:
            if rank < len(stories) and len(chosen) < limit and stories[rank]["title"].casefold() not in seen:
                seen.add(stories[rank]["title"].casefold())
                chosen.append(stories[rank])
    return chosen, [p for _s, p in got if p]
