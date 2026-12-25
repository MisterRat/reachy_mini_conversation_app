"""Read events from a calendar link (iCalendar, RFC 5545) with the standard library only (local-first fork).

Covers what calendar programs really write: time zones by name (also Windows'),
all-day events, repeats (daily, weekly, monthly, yearly, with their options),
exceptions and moved occurrences. Old events are skipped before they are
parsed, so a calendar of many years stays quick on the robot.
"""

from __future__ import annotations
import re
import logging
from typing import Any
from calendar import monthrange
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from dataclasses import dataclass
from collections.abc import Iterator


logger = logging.getLogger(__name__)

DAYS = ("MO", "TU", "WE", "TH", "FR", "SA", "SU")
MAX_PERIODS = 20000
MAX_TEXT = 200
# The names Outlook and Exchange use, for the zones most people live in.
WINDOWS_ZONES = {
    "UTC": "UTC",
    "GMT Standard Time": "Europe/London",
    "Greenwich Standard Time": "Atlantic/Reykjavik",
    "W. Europe Standard Time": "Europe/Berlin",
    "Central Europe Standard Time": "Europe/Budapest",
    "Central European Standard Time": "Europe/Warsaw",
    "Romance Standard Time": "Europe/Paris",
    "E. Europe Standard Time": "Europe/Chisinau",
    "FLE Standard Time": "Europe/Kiev",
    "GTB Standard Time": "Europe/Bucharest",
    "Turkey Standard Time": "Europe/Istanbul",
    "Israel Standard Time": "Asia/Jerusalem",
    "Russian Standard Time": "Europe/Moscow",
    "South Africa Standard Time": "Africa/Johannesburg",
    "Arabian Standard Time": "Asia/Dubai",
    "India Standard Time": "Asia/Kolkata",
    "SE Asia Standard Time": "Asia/Bangkok",
    "China Standard Time": "Asia/Shanghai",
    "Singapore Standard Time": "Asia/Singapore",
    "Taipei Standard Time": "Asia/Taipei",
    "Tokyo Standard Time": "Asia/Tokyo",
    "Korea Standard Time": "Asia/Seoul",
    "W. Australia Standard Time": "Australia/Perth",
    "Cen. Australia Standard Time": "Australia/Adelaide",
    "AUS Eastern Standard Time": "Australia/Sydney",
    "E. Australia Standard Time": "Australia/Brisbane",
    "New Zealand Standard Time": "Pacific/Auckland",
    "Newfoundland Standard Time": "America/St_Johns",
    "Atlantic Standard Time": "America/Halifax",
    "Eastern Standard Time": "America/New_York",
    "Central Standard Time": "America/Chicago",
    "Mountain Standard Time": "America/Denver",
    "US Mountain Standard Time": "America/Phoenix",
    "Pacific Standard Time": "America/Los_Angeles",
    "Alaskan Standard Time": "America/Anchorage",
    "Hawaiian Standard Time": "Pacific/Honolulu",
    "E. South America Standard Time": "America/Sao_Paulo",
    "Argentina Standard Time": "America/Buenos_Aires",
    "SA Pacific Standard Time": "America/Bogota",
    "Central Standard Time (Mexico)": "America/Mexico_City",
}


@dataclass(frozen=True)
class Event:
    """One occurrence, in the reader's own time zone."""

    start: datetime
    end: datetime
    title: str
    place: str = ""
    all_day: bool = False


@dataclass
class _Raw:
    uid: str
    start: datetime  # wall-clock time in *zone* (no tzinfo), midnight for an all-day event
    length: timedelta
    zone: ZoneInfo | None  # None: all day, or a time without a zone (it means "wherever you are")
    all_day: bool
    rule: dict[str, str]
    more: list[datetime]
    skip: set[datetime]
    replaces: datetime | None  # the occurrence this one was moved from
    title: str
    place: str
    cancelled: bool


def zone(name: str) -> ZoneInfo | None:
    """Return the time zone a calendar means by *name*, if it is known."""
    name = name.strip().strip('"')
    tries = [WINDOWS_ZONES.get(name, name), "/".join(name.split("/")[-2:]), "/".join(name.split("/")[-3:])]
    for each in tries:
        try:
            return ZoneInfo(each.lstrip("/"))
        except (ZoneInfoNotFoundError, ValueError, OSError):
            continue
    return None


def _unescape(text: str) -> str:
    plain = re.sub(r"\\(.)", lambda m: "\n" if m[1] in "nN" else m[1], text)
    return " ".join(plain.split())[:MAX_TEXT]


def _lines(block: str) -> Iterator[tuple[str, dict[str, str], str]]:
    """Give each property's name, parameters and value."""
    nested = 0
    for line in block.split("\n"):
        upper = line[:6].upper()
        if upper == "BEGIN:":
            nested += 1
        elif line[:4].upper() == "END:":
            nested -= 1
        elif nested == 0:  # not an alarm inside the event
            m = re.match(r'([A-Za-z0-9-]+)((?:;[A-Za-z0-9-]+=(?:"[^"]*"|[^";:])*)*):(.*)', line)
            if m:
                params = dict(p.split("=", 1) for p in re.findall(r';([A-Za-z0-9-]+=(?:"[^"]*"|[^";:])*)', m[2]))
                yield m[1].upper(), {k.upper(): v.strip('"') for k, v in params.items()}, m[3].strip()


def _moment(value: str, params: dict[str, str], here: ZoneInfo) -> tuple[datetime, ZoneInfo | None, bool]:
    """Read "20261224T070000Z", or with a zone, or a bare date: (wall-clock time, its zone, all day)."""
    value = value.strip()
    if len(value) == 8 or params.get("VALUE", "").upper() == "DATE":
        return datetime.strptime(value[:8], "%Y%m%d"), None, True
    wall = datetime.strptime(value.rstrip("Zz")[:15], "%Y%m%dT%H%M%S")
    if value[-1] in "Zz":
        return wall, ZoneInfo("UTC"), False
    if "TZID" in params:
        found = zone(params["TZID"])
        if found is None:
            logger.info("Calendar: unknown time zone %r, taken as local", params["TZID"])
        return wall, found or here, False
    return wall, None, False


def _span(text: str) -> timedelta:
    m = re.fullmatch(r"\+?P(?:(\d+)W)?(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?", text.strip())
    if not m:
        return timedelta(0)
    weeks, days, hours, minutes, seconds = (int(g or 0) for g in m.groups())
    return timedelta(weeks=weeks, days=days, hours=hours, minutes=minutes, seconds=seconds)


def _event(block: str, here: ZoneInfo) -> _Raw | None:
    single: dict[str, tuple[dict[str, str], str]] = {}
    lists: dict[str, list[tuple[dict[str, str], str]]] = {"EXDATE": [], "RDATE": []}
    for name, params, value in _lines(block):
        if name in lists:
            lists[name] += [(params, v.split("/")[0]) for v in value.split(",") if v]
        else:
            single.setdefault(name, (params, value))
    if "DTSTART" not in single:
        return None
    params, value = single["DTSTART"]
    start, its_zone, all_day = _moment(value, params, here)

    def on_its_clock(params: dict[str, str], value: str) -> datetime:
        wall, z, whole_day = _moment(value, params, here)
        if whole_day and not all_day:
            return datetime.combine(wall.date(), start.time())
        if z is None or its_zone is None or z == its_zone:
            return wall
        return wall.replace(tzinfo=z).astimezone(its_zone).replace(tzinfo=None)

    length = timedelta(days=1) if all_day else timedelta(0)
    if "DTEND" in single:
        length = on_its_clock(*single["DTEND"]) - start
    elif "DURATION" in single:
        length = _span(single["DURATION"][1])
    rule = dict(p.split("=", 1) for p in single.get("RRULE", ({}, ""))[1].upper().split(";") if "=" in p)
    if "UNTIL" in rule:
        until = on_its_clock({}, rule["UNTIL"])
        rule["UNTIL"] = (until if len(rule["UNTIL"]) > 8 else until.replace(hour=23, minute=59)).isoformat()
    return _Raw(
        uid=single.get("UID", ({}, ""))[1],
        start=start,
        length=max(length, timedelta(0)),
        zone=its_zone,
        all_day=all_day,
        rule=rule,
        more=[on_its_clock(*v) for v in lists["RDATE"]],
        skip={on_its_clock(*v) for v in lists["EXDATE"]},
        replaces=on_its_clock(*single["RECURRENCE-ID"]) if "RECURRENCE-ID" in single else None,
        title=_unescape(single.get("SUMMARY", ({}, ""))[1]) or "(no title)",
        place=_unescape(single.get("LOCATION", ({}, ""))[1]),
        cancelled=single.get("STATUS", ({}, ""))[1].upper() == "CANCELLED",
    )


# ---------------------------------------------------------------- repeats


def _in_month(year: int, month: int, by_day: list[tuple[int, int]], by_month_day: list[int], day: int) -> list[date]:
    last = monthrange(year, month)[1]
    if not by_day and not by_month_day:
        return [date(year, month, day)] if day <= last else []
    found = {date(year, month, d) for d in range(1, last + 1)}
    if by_month_day:
        found &= {date(year, month, d if d > 0 else last + 1 + d) for d in by_month_day if 1 <= abs(d) <= last}
    if by_day:
        wanted: set[date] = set()
        for nth, weekday in by_day:
            all_of = [date(year, month, d) for d in range(1, last + 1) if date(year, month, d).weekday() == weekday]
            wanted |= set(all_of if nth == 0 else all_of[nth - 1 : nth] if nth > 0 else all_of[nth:][:1])
        found &= wanted
    return sorted(found)


def _period(freq: str, first: date, step: int, rule: dict[str, Any]) -> list[date]:
    """Return the days of the *step*-th day, week, month or year after *first* that the rule picks."""
    by_day, by_month_day, by_month = rule["BYDAY"], rule["BYMONTHDAY"], rule["BYMONTH"]
    if freq == "DAILY":
        day = first + timedelta(days=step)
        fits = (not by_day or day.weekday() in {w for _n, w in by_day}) and (
            not by_month_day or day in _in_month(day.year, day.month, [], by_month_day, 1)
        )
        days = [day] if fits else []
    elif freq == "WEEKLY":
        monday = first - timedelta(days=(first.weekday() - rule["WKST"]) % 7) + timedelta(weeks=step)
        weekdays = {w for _n, w in by_day} or {first.weekday()}
        days = [d for d in (monday + timedelta(days=n) for n in range(7)) if d.weekday() in weekdays]
    elif freq == "MONTHLY":
        months = first.year * 12 + first.month - 1 + step
        days = _in_month(months // 12, months % 12 + 1, by_day, by_month_day, first.day)
    else:
        year = first.year + step
        if by_day and not by_month and not by_month_day:  # "the 20th Monday of the year"
            every = [date(year, 1, 1) + timedelta(days=n) for n in range(366 if monthrange(year, 2)[1] == 29 else 365)]
            chosen: set[date] = set()
            for nth, weekday in by_day:
                all_of = [d for d in every if d.weekday() == weekday]
                chosen |= set(all_of if nth == 0 else all_of[nth - 1 : nth] if nth > 0 else all_of[nth:][:1])
            days = sorted(chosen)
        else:
            days = [
                d
                for month in (by_month or ([first.month] if not by_month_day else range(1, 13)))
                for d in _in_month(year, month, by_day, by_month_day, first.day)
            ]
    if by_month:
        days = [d for d in days if d.month in by_month]
    if rule["BYSETPOS"]:
        days = sorted({days[p - 1 if p > 0 else p] for p in rule["BYSETPOS"] if 1 <= abs(p) <= len(days)})
    return days


def _numbers(text: str) -> list[int]:
    return [int(n) for n in text.split(",") if n]


def repeats(start: datetime, raw_rule: dict[str, str], after: datetime, before: datetime) -> Iterator[datetime]:
    """Give the times a rule repeats at, from *after* up to *before* (wall-clock times)."""
    freq = raw_rule.get("FREQ", "")
    if freq not in {"DAILY", "WEEKLY", "MONTHLY", "YEARLY"}:
        raise ValueError(f"a repeat this app doesn't know ({freq or 'none'})")
    rule: dict[str, Any] = {
        "BYDAY": [
            (int(m[1] or 0), DAYS.index(m[2]))
            for m in re.finditer(r"([+-]?\d+)?(MO|TU|WE|TH|FR|SA|SU)", raw_rule.get("BYDAY", ""))
        ],
        "WKST": DAYS.index(raw_rule.get("WKST", "MO")),
        **{k: _numbers(raw_rule.get(k, "")) for k in ("BYMONTHDAY", "BYMONTH", "BYSETPOS")},
    }
    every = max(1, int(raw_rule.get("INTERVAL", "1")))
    left = int(raw_rule["COUNT"]) if "COUNT" in raw_rule else None
    until = datetime.fromisoformat(raw_rule["UNTIL"]) if "UNTIL" in raw_rule else None
    first = start.date()
    step = 0
    if left is None and after > start:  # nothing to count: go straight to the period before *after*
        gone = (after.date() - first).days
        passed = {"DAILY": gone, "WEEKLY": gone // 7, "MONTHLY": gone // 31, "YEARLY": gone // 366}[freq]
        step = max(0, passed // every - 1)
    for _ in range(MAX_PERIODS):
        days = _period(freq, first, step * every, rule)
        step += 1
        for day in days:
            moment = datetime.combine(day, start.time())
            if moment < start:
                continue
            if (until is not None and moment > until) or moment >= before or left == 0:
                return
            if left is not None:
                left -= 1
            if moment >= after:
                yield moment
        try:  # a period without a day: has the time of interest passed?
            begun = first + timedelta(
                days=(step - 1) * every * {"DAILY": 1, "WEEKLY": 7, "MONTHLY": 28, "YEARLY": 365}[freq] - 7
            )
        except OverflowError:
            return
        if begun >= before.date():
            return


# ---------------------------------------------------------------- the calendar

_DATE = re.compile(r"^DTSTART[^:\n]*:(\d{8})", re.M | re.I)
_END = re.compile(r"^DTEND[^:\n]*:(\d{8})", re.M | re.I)
_REPEATS = re.compile(r"^(?:RRULE|RDATE|RECURRENCE-ID|DURATION)[;:]", re.M | re.I)


def read(text: str, after: datetime, before: datetime) -> list[Event]:
    """Return what happens from *after* up to *before* (both with the reader's time zone), soonest first."""
    here = after.tzinfo
    if not isinstance(here, ZoneInfo):
        raise TypeError("after needs a ZoneInfo time zone")
    text = re.sub(r"\r?\n[ \t]", "", text).replace("\r\n", "\n")
    if "BEGIN:VCALENDAR" not in text[:2000].upper():
        raise ValueError("not a calendar")
    from_day, to_day = (
        (after - timedelta(days=2)).strftime("%Y%m%d"),
        (before + timedelta(days=2)).strftime("%Y%m%d"),
    )
    found: list[_Raw] = []
    for block in re.findall(r"^BEGIN:VEVENT\n(.*?)^END:VEVENT", text, re.M | re.S | re.I):
        begins, ends = _DATE.search(block), _END.search(block)
        if begins and not _REPEATS.search(block):
            if begins[1] > to_day or (ends[1] if ends else begins[1]) < from_day:
                continue
        try:
            event = _event(block, here)
        except (ValueError, KeyError, IndexError) as exc:
            logger.info("Calendar: an event was skipped (%s)", type(exc).__name__)
            continue
        if event is not None:
            found.append(event)
    moved: dict[str, set[datetime]] = {}
    for event in found:
        if event.replaces is not None:
            moved.setdefault(event.uid, set()).add(event.replaces)

    events: list[Event] = []
    for event in found:
        if event.cancelled:
            continue
        its = event.zone or here
        wall_after = after.astimezone(its).replace(tzinfo=None) - event.length - timedelta(days=1)
        wall_before = before.astimezone(its).replace(tzinfo=None) + timedelta(days=1)
        times = {event.start, *event.more}
        if event.rule and event.replaces is None:
            try:
                times |= set(repeats(event.start, event.rule, wall_after, wall_before))
            except (ValueError, IndexError) as exc:
                logger.info("Calendar: a repeat wasn't understood (%s)", type(exc).__name__)
        if event.replaces is None:
            times -= event.skip | moved.get(event.uid, set())
        for wall in times:
            start = wall.replace(tzinfo=its).astimezone(here)
            # Wall-clock length for whole days (a day may have 23 hours), real time otherwise.
            end = (
                (wall + event.length).replace(tzinfo=its).astimezone(here)
                if event.all_day
                else datetime.fromtimestamp(start.timestamp() + event.length.total_seconds(), here)
            )
            if start < before and (end > after or (start == end and start >= after)):
                events.append(Event(start, end, event.title, event.place, event.all_day))
    return sorted(events, key=lambda e: (e.start, not e.all_day, e.title))
