"""News for where the household lives."""

import asyncio
from typing import Any
from unittest.mock import MagicMock

import pytest

from reachy_mini_conversation_app import feeds
from reachy_mini_conversation_app.tools.news import HOME_ENV, News


def _feed(name: str, *titles: str) -> str:
    items = "".join(
        f"<item><title>{t}</title><pubDate>Thu, 24 Dec 2026 {20 - i:02}:00:00 GMT</pubDate></item>"
        for i, t in enumerate(titles)
    )
    return f"<rss><channel><title>{name}</title>{items}</channel></rss>"


def test_stories_about_home_come_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """A story that names the town, region or country goes before newer ones that don't."""
    world = _feed(
        "World", "Storm in Australia", "Court rules on glasses", "Illinois opens a bridge", "Pillinois is no place"
    )
    monkeypatch.setattr(feeds, "fetch", lambda _url: world)
    titles = lambda **more: [s["title"] for s in feeds.news(["https://example.org/a"], **more)[0]]  # noqa: E731
    assert titles()[0] == "Storm in Australia"
    assert titles(home="Springfield, Illinois, United States") == [
        "Illinois opens a bridge",
        "Storm in Australia",
        "Court rules on glasses",
        "Pillinois is no place",
    ]


def test_the_ai_is_told_where_home_is(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only when it is set, and only in the answer to the AI."""
    asked: list[Any] = []
    monkeypatch.setattr(feeds, "news", lambda *a: asked.append(a) or ([], []))
    monkeypatch.setenv(HOME_ENV, "Springfield, Illinois, United States")
    assert asyncio.run(News()(MagicMock()))["home"] == "Springfield, Illinois, United States"
    monkeypatch.delenv(HOME_ENV)
    assert "home" not in asyncio.run(News()(MagicMock()))
    assert [a[2] for a in asked] == [14, 8]
