"""remember / forget keep what Reachy knows with the person it is about (face recognition)."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini_conversation_app import faces
from reachy_mini_conversation_app.tools.forget import Forget
from reachy_mini_conversation_app.tools.remember import Remember
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies


class _Engine:
    def __init__(self, _folder: object) -> None:
        pass


def _watcher(tmp_path: Path) -> faces.FaceWatcher:
    watcher = faces.FaceWatcher(_Engine, faces.PeopleStore(tmp_path / "people.json"), lambda: None, lambda _t: None)  # type: ignore[arg-type]
    fp = np.zeros(128, dtype=np.float32)
    fp[0] = 1.0
    watcher.seen_by_studio([((0.0, 0.0, 120.0, 120.0), fp)])
    return watcher


def _deps(watcher: faces.FaceWatcher | None) -> ToolDependencies:
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    deps.faces = watcher
    return deps


@pytest.mark.asyncio
async def test_memories_need_to_know_who_it_is(tmp_path: Path) -> None:
    """Without face recognition there is nobody to keep a memory with."""
    assert "Recognise people" in (await Remember()(_deps(None), fact="Likes jazz"))["error"]
    assert "Recognise people" in (await Forget()(_deps(None), query="jazz"))["error"]
    watcher = _watcher(tmp_path)
    assert "remember_person" in (await Remember()(_deps(watcher), fact="Likes jazz"))["error"]


@pytest.mark.asyncio
async def test_remember_and_forget_go_with_the_person(tmp_path: Path) -> None:
    """A fact is kept with the person in view, and forgetting removes it from them."""
    watcher = _watcher(tmp_path)
    assert watcher.remember("Ana", [])["ok"]
    assert (await Remember()(_deps(watcher), fact="Likes jazz"))["ok"]
    assert (await Remember()(_deps(watcher), fact="Has a dog named Mochi"))["ok"]
    person = watcher.store.find_by_name("Ana")
    assert person is not None and person.details == ["Likes jazz", "Has a dog named Mochi"]

    result = await Forget()(_deps(watcher), query="JAZZ")
    assert result["forgotten"] == ["Likes jazz"]
    assert "nothing was forgotten" in (await Forget()(_deps(watcher), query="cats"))["error"]
    person = watcher.store.find_by_name("Ana")
    assert person is not None and person.details == ["Has a dog named Mochi"]


@pytest.mark.asyncio
async def test_forget_rejects_empty_query(tmp_path: Path) -> None:
    """A blank query is rejected before touching anyone."""
    assert (await Forget()(_deps(_watcher(tmp_path)), query="  ")) == {"error": "query must be a non-empty string"}
