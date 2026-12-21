"""Face recognition: alignment math, the people file, and who gets greeted when."""

import os
from typing import Any
from pathlib import Path

import numpy as np
import pytest

from reachy_mini_conversation_app import faces


def _unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=128).astype(np.float32)
    return v / np.linalg.norm(v)


def test_alignment_maps_landmarks_onto_the_template() -> None:
    """A face rotated, scaled and moved in the frame lands on ArcFace's template."""
    angle, scale, shift = 0.3, 2.5, np.array([140.0, 60.0])
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    src = (faces._TEMPLATE @ rot.T) * scale + shift
    m = faces.similarity_transform(src.astype(np.float32), faces._TEMPLATE)
    mapped = src @ m[:, :2].T + m[:, 2]
    assert np.allclose(mapped, faces._TEMPLATE, atol=1e-3)


def test_warp_samples_the_right_pixels() -> None:
    """The identity map copies the image; a shift moves it."""
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    img[5, 7] = 255
    same = faces.warp_affine(img, np.array([[1.0, 0, 0], [0, 1.0, 0]]), 20)
    assert same[5, 7, 0] == 255
    moved = faces.warp_affine(img, np.array([[1.0, 0, 3], [0, 1.0, 2]]), 20)
    assert moved[7, 10, 0] == 255


def test_people_file_is_private_and_round_trips(tmp_path: Path) -> None:
    """People are saved readable only by the app, and found again by their faceprint."""
    store = faces.PeopleStore(tmp_path / "people.json")
    dana = store.add("Dana", ["likes fishing", ""], [_unit(1), _unit(1) * 0.99 + _unit(2) * 0.01])
    if os.name == "posix":  # Windows has no owner-only file mode
        assert (os.stat(store.path).st_mode & 0o777) == 0o600
    again = faces.PeopleStore(tmp_path / "people.json")
    person, score = again.match(_unit(1))
    assert person is not None and person.name == "Dana" and score > 0.9
    assert again.match(_unit(7))[0] is None  # someone else
    assert person.details == ["likes fishing"] and "faceprints" not in str(again.all()[0].public()["details"])
    again.update(dana.id, add_details=["works nights", "likes fishing"])
    assert again.get(dana.id).details == ["likes fishing", "works nights"]  # type: ignore[union-attr]
    assert again.forget(dana.id) and again.all() == []


class FakeEngine:
    """Stands in for YuNet + SFace: the 'frame' is just which face (seed) is in view, or None."""

    def detect(self, frame: Any) -> list[faces.FoundFace]:
        """Find the one face in view, if any."""
        if frame["seed"] is None:
            return []
        return [faces.FoundFace(box=(0.0, 0.0, 120.0, 120.0), landmarks=faces._TEMPLATE.copy(), score=0.9)]

    def faceprint(self, frame: Any, face: faces.FoundFace) -> np.ndarray:
        """Return the faceprint of whoever is in view."""
        return _unit(frame["seed"])


def test_new_people_are_greeted_then_remembered_then_recognised(tmp_path: Path) -> None:
    """Someone new: one hello; remember_person saves them; next time they're greeted by name."""
    told: list[str] = []
    clock = [0.0]
    store = faces.PeopleStore(tmp_path / "people.json")
    watcher = faces.FaceWatcher(FakeEngine, store, lambda: None, told.append, clock=lambda: clock[0])  # type: ignore[arg-type]

    for _ in range(faces.STRANGER_FRAMES + 2):
        clock[0] += 1
        watcher.check({"seed": 5})
    assert told == [faces.STRANGER_PROMPT]  # once, not every second

    result = watcher.remember("Sam", ["the neighbour", "plays guitar"])
    assert result["ok"] and result["remembered"] == "Sam"
    assert watcher.add_details(["has a dog called Rex"])["details"][-1] == "has a dog called Rex"

    # Sam leaves; much later comes back: greeted by name with what Reachy knows.
    clock[0] += 60
    watcher.check({"seed": None})
    clock[0] += faces.REGREET_AFTER_S + 1
    watcher.check({"seed": 5})
    assert "Sam is in front of you" in told[-1] and "plays guitar" in told[-1] and "Rex" in told[-1]
    count = len(told)
    clock[0] += 5
    watcher.check({"seed": 5})
    assert len(told) == count  # not greeted again a moment later

    assert watcher.forget()["forgotten"] == "Sam"
    assert store.all() == []


def test_studio_does_the_work_then_the_robot_takes_over(tmp_path: Path) -> None:
    """Faces found by Studio count like the robot's own; without Studio the robot checks itself again."""
    told: list[str] = []
    clock = [0.0]
    store = faces.PeopleStore(tmp_path / "people.json")
    watcher = faces.FaceWatcher(FakeEngine, store, lambda: None, told.append, clock=lambda: clock[0])  # type: ignore[arg-type]
    assert not watcher.studio_helping

    for _ in range(faces.STRANGER_FRAMES):
        clock[0] += faces.CHECK_INTERVAL_S
        watcher.seen_by_studio([((0.0, 0.0, 120.0, 120.0), _unit(7) * 3)])  # any length: made unit
    assert told == [faces.STRANGER_PROMPT]
    assert watcher.studio_helping
    assert watcher.remember("Ana", [])["ok"]

    clock[0] += faces.STUDIO_HELPS_FOR_S + 1
    assert not watcher.studio_helping  # Studio closed: the robot's own checks resume
    watcher.seen_by_studio([((0.0, 0.0, 20.0, 20.0), _unit(7))])  # too small to count: nobody there
    assert watcher.current is not None  # not gone yet (GONE_AFTER_S)


def test_remember_needs_someone_in_view(tmp_path: Path) -> None:
    """With nobody in front of the camera there is no face to remember."""
    watcher = faces.FaceWatcher(FakeEngine, faces.PeopleStore(tmp_path / "p.json"), lambda: None, lambda _t: None)  # type: ignore[arg-type]
    assert "error" in watcher.remember("Sam", [])


@pytest.mark.skipif(
    not os.environ.get("REACHY_FACE_MODELS"), reason="set REACHY_FACE_MODELS to a folder with the two models"
)
def test_real_models_load_and_run() -> None:
    """The real YuNet and SFace load (checksums), find nothing in an empty frame, and give unit faceprints."""
    engine = faces.FaceEngine(Path(os.environ["REACHY_FACE_MODELS"]))
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    assert engine.detect(frame) == []
    face = faces.FoundFace(box=(500.0, 200.0, 200.0, 200.0), landmarks=faces._TEMPLATE * 2 + 500, score=1.0)
    vec = engine.faceprint(frame, face)
    assert vec.shape == (128,) and abs(float(np.linalg.norm(vec)) - 1) < 1e-3


def test_after_learning_a_name_reachy_keeps_getting_to_know_them(tmp_path: Path) -> None:
    """Remembering a name isn't the end of it: Reachy is told to keep chatting while it knows little."""
    clock = [0.0]
    watcher = faces.FaceWatcher(
        FakeEngine,
        faces.PeopleStore(tmp_path / "people.json"),
        lambda: None,
        lambda _t: None,  # type: ignore[arg-type]
        clock=lambda: clock[0],
    )
    watcher.seen_by_studio([((0.0, 0.0, 120.0, 120.0), _unit(3))])
    result = watcher.remember("Ana", [])
    assert result["ok"] and "small talk" in result["next"]
    person = watcher.store.find_by_name("Ana")
    assert person is not None and "get to know them" in faces.known_prompt(person)
    full = watcher.store.update(person.id, add_details=["teacher", "likes jazz", "lives nearby"])
    assert full is not None and "get to know" not in faces.known_prompt(full)
