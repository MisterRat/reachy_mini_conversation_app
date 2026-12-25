"""Face recognition: Reachy remembers the people it meets.

While Reachy talks on its own and this is switched on, a photo is taken every
3 seconds (the camera never streams for this).  While Studio is running it does
the face work on its own computer: it asks for the photo (``faces.photo``) and
sends back what it found (``faces.seen``), so the robot only takes the photo.
When Studio stops, the robot goes back to doing it itself. Faces are found with YuNet and turned into a faceprint
(128 numbers) with SFace, both small ONNX models from OpenCV's model zoo that
Studio copies to the robot (models_dir()). No picture is kept: only faceprints,
the name and what the person told Reachy, in ``faces/people.json`` in the app's
folder, readable only by the app.

* someone known, not greeted for a while: the conversation is told their name and
  what Reachy remembers, and Reachy greets them.
* someone new: Reachy says hello, introduces itself and learns their name and a
  few basics through small talk; the AI then calls ``remember_person`` (tools/),
  which saves the faceprints seen of them with what it learned.
"""

from __future__ import annotations
import os
import json
import math
import time
import uuid
import hashlib
import logging
import threading
from typing import Any, TypeVar
from pathlib import Path
from collections import deque
from dataclasses import field, dataclass
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray


logger = logging.getLogger(__name__)
T = TypeVar("T")

FOLDER = "faces"
PEOPLE_FILE = "people.json"
DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_FILE = "face_recognition_sface_2021dec.onnx"
# OpenCV model zoo (github.com/opencv/opencv_zoo): YuNet (MIT) and SFace (Apache-2.0).
MODEL_SHA256 = {
    DETECTOR_FILE: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    RECOGNIZER_FILE: "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
}
DETECT_SIZE = 640  # the YuNet model's fixed input
MATCH_THRESHOLD = 0.363  # SFace cosine similarity for "same person" (OpenCV's value)
UNSURE_BELOW = 0.25  # between this and MATCH_THRESHOLD: maybe someone known, in poor light; not "new" yet
VOTES = 3  # who is there is decided over the last few photos...
VOTES_NEEDED = 2  # ...when at least this many of them agree
UNSURE_FOR = 4  # photos in a row that are "maybe someone known" before Reachy decides it's someone new
SAME_STRANGER = 0.30  # looser: consecutive frames of one new face
MIN_FACE_PX = 60  # smaller faces are too far away to recognise well
MIN_SCORE = 0.75
MAX_FACEPRINTS = 12
CHECK_INTERVAL_S = 3.0  # one photo every 3 seconds
STRANGER_FRAMES = 2  # a new face must be seen in this many photos in a row
STUDIO_HELPS_FOR_S = 2.5 * CHECK_INTERVAL_S  # no word from Studio for this long: the robot takes over again
REGREET_AFTER_S = 30 * 60
STRANGER_REGREET_S = 5 * 60
GONE_AFTER_S = 10.0
LEARN_EVERY_S = 30.0  # at most this often a new faceprint of the same person
MAX_OTHERS = 3  # how many people besides the closest one are looked at in a photo

# ArcFace's 5-point template in the 112x112 aligned face: right eye, left eye, nose, mouth corners.
_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)


def faces_dir(instance_path: str | Path | None) -> Path | None:
    """Return the folder holding the models and the people file."""
    return None if instance_path is None else Path(instance_path) / FOLDER


def models_dir(instance_path: str | Path | None) -> Path | None:
    """Return where Studio puts the two models."""
    folder = faces_dir(instance_path)
    return None if folder is None else folder / "models"


def models_ready(instance_path: str | Path | None) -> bool:
    """Whether both models are in place (checked properly when loaded)."""
    folder = models_dir(instance_path)
    return folder is not None and all((folder / name).is_file() for name in MODEL_SHA256)


# ---------------------------------------------------------------- the models


@dataclass(frozen=True)
class FoundFace:
    """A face in pixel coordinates: box (x, y, w, h), five landmarks, confidence."""

    box: tuple[float, float, float, float]
    landmarks: NDArray[np.float32]  # 5 x 2
    score: float


def _resize_nearest(image: NDArray[np.uint8], height: int, width: int) -> NDArray[np.uint8]:
    rows = np.minimum((np.arange(height) * image.shape[0] / height).astype(np.int64), image.shape[0] - 1)
    cols = np.minimum((np.arange(width) * image.shape[1] / width).astype(np.int64), image.shape[1] - 1)
    out: NDArray[np.uint8] = image[rows][:, cols]
    return out


def _nms(boxes: NDArray[np.float32], scores: NDArray[np.float32], threshold: float = 0.3) -> list[int]:
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = x1 + boxes[:, 2], y1 + boxes[:, 3]
    area = boxes[:, 2] * boxes[:, 3]
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = w * h
        order = rest[inter / (area[i] + area[rest] - inter + 1e-6) <= threshold]
    return keep


def similarity_transform(src: NDArray[np.float32], dst: NDArray[np.float32]) -> NDArray[np.float64]:
    """2x3 matrix mapping *src* points onto *dst* by rotation, uniform scale and shift (Umeyama)."""
    src, dst = src.astype(np.float64), dst.astype(np.float64)
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    s0, d0 = src - mu_s, dst - mu_d
    cov = d0.T @ s0 / len(src)
    u, sig, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1
    rot = u @ np.diag(d) @ vt
    var = (s0**2).sum() / len(src)
    scale = (sig * d).sum() / var if var > 0 else 1.0
    m = np.zeros((2, 3))
    m[:, :2] = scale * rot
    m[:, 2] = mu_d - scale * rot @ mu_s
    return m


def warp_affine(image: NDArray[np.uint8], m: NDArray[np.float64], size: int) -> NDArray[np.uint8]:
    """Sample *image* (H x W x 3) into a size x size output through the 2x3 map *m* (bilinear)."""
    full = np.vstack([m, [0.0, 0.0, 1.0]])
    inv = np.linalg.inv(full)[:2]
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    sx = inv[0, 0] * xs + inv[0, 1] * ys + inv[0, 2]
    sy = inv[1, 0] * xs + inv[1, 1] * ys + inv[1, 2]
    h, w = image.shape[:2]
    x0 = np.clip(np.floor(sx).astype(np.int64), 0, w - 1)
    y0 = np.clip(np.floor(sy).astype(np.int64), 0, h - 1)
    x1, y1 = np.clip(x0 + 1, 0, w - 1), np.clip(y0 + 1, 0, h - 1)
    fx = np.clip(sx - np.floor(sx), 0, 1)[..., None]
    fy = np.clip(sy - np.floor(sy), 0, 1)[..., None]
    img = image.astype(np.float32)
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bottom = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    out = top * (1 - fy) + bottom * fy
    outside = (sx < 0) | (sy < 0) | (sx > w - 1) | (sy > h - 1)
    out[outside] = 0
    result: NDArray[np.uint8] = out.astype(np.uint8)
    return result


class FaceEngine:
    """YuNet (find faces) and SFace (faceprints) on ONNX Runtime, one CPU thread each."""

    def __init__(self, folder: Path) -> None:
        """Load both models from *folder*, checking their SHA-256 first."""
        import onnxruntime as ort

        sessions = {}
        for name, checksum in MODEL_SHA256.items():
            path = folder / name
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError(f"{name} isn't the expected model file")
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            sessions[name] = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
        self._detector = sessions[DETECTOR_FILE]
        self._recognizer = sessions[RECOGNIZER_FILE]
        self._det_input = self._detector.get_inputs()[0].name
        self._det_outputs = [o.name for o in self._detector.get_outputs()]
        self._rec_input = self._recognizer.get_inputs()[0].name

    def detect(self, frame_bgr: NDArray[np.uint8]) -> list[FoundFace]:
        """Return the faces in a BGR frame, most confident first."""
        h, w = frame_bgr.shape[:2]
        scale = DETECT_SIZE / max(h, w)
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        canvas = np.zeros((DETECT_SIZE, DETECT_SIZE, 3), dtype=np.uint8)
        canvas[:nh, :nw] = _resize_nearest(frame_bgr, nh, nw)
        blob = canvas.astype(np.float32).transpose(2, 0, 1)[np.newaxis]
        out = dict(zip(self._det_outputs, self._detector.run(None, {self._det_input: blob})))
        boxes, scores, marks = [], [], []
        for stride in (8, 16, 32):
            cols = DETECT_SIZE // stride
            score = np.sqrt(
                np.clip(out[f"cls_{stride}"][0, :, 0], 0, 1) * np.clip(out[f"obj_{stride}"][0, :, 0], 0, 1)
            )
            idx = np.nonzero(score >= MIN_SCORE)[0]
            if idx.size == 0:
                continue
            bbox = out[f"bbox_{stride}"][0][idx]
            kps = out[f"kps_{stride}"][0][idx]
            cx = (idx % cols + bbox[:, 0]) * stride
            cy = (idx // cols + bbox[:, 1]) * stride
            bw, bh = np.exp(bbox[:, 2]) * stride, np.exp(bbox[:, 3]) * stride
            boxes.append(np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1))
            scores.append(score[idx])
            pts = np.empty((idx.size, 5, 2), dtype=np.float32)
            for p in range(5):
                pts[:, p, 0] = (idx % cols + kps[:, 2 * p]) * stride
                pts[:, p, 1] = (idx // cols + kps[:, 2 * p + 1]) * stride
            marks.append(pts)
        if not boxes:
            return []
        all_boxes = np.concatenate(boxes).astype(np.float32)
        all_scores = np.concatenate(scores).astype(np.float32)
        all_marks = np.concatenate(marks)
        return [
            FoundFace(
                box=(
                    float(all_boxes[i, 0]) / scale,
                    float(all_boxes[i, 1]) / scale,
                    float(all_boxes[i, 2]) / scale,
                    float(all_boxes[i, 3]) / scale,
                ),
                landmarks=(all_marks[i] / scale).astype(np.float32),
                score=float(all_scores[i]),
            )
            for i in _nms(all_boxes, all_scores)
        ]

    def faceprint(self, frame_bgr: NDArray[np.uint8], face: FoundFace) -> NDArray[np.float32]:
        """Return the face's faceprint: 128 numbers, length 1."""
        aligned = warp_affine(frame_bgr, similarity_transform(face.landmarks, _TEMPLATE), 112)
        blob = aligned[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[np.newaxis]  # SFace wants RGB, 0-255
        vec = np.asarray(self._recognizer.run(None, {self._rec_input: blob})[0][0], dtype=np.float32)
        unit: NDArray[np.float32] = (vec / (np.linalg.norm(vec) + 1e-9)).astype(np.float32)
        return unit


# ---------------------------------------------------------------- the people Reachy knows


@dataclass
class Person:
    """Someone Reachy has met."""

    id: str
    name: str
    details: list[str] = field(default_factory=list)
    faceprints: list[list[float]] = field(default_factory=list)
    first_seen: float = 0.0
    last_seen: float = 0.0
    times_seen: int = 0
    # The everyday helper's part (household.py): part of the household, messages waiting for them, what to ask later.
    household: bool = False
    messages: list[dict[str, Any]] = field(default_factory=list)
    topics: list[dict[str, Any]] = field(default_factory=list)
    briefed_on: str = ""
    asked_on: str = ""

    def public(self) -> dict[str, Any]:
        """Return what Studio shows: everything but the faceprints themselves."""
        return {
            "id": self.id,
            "name": self.name,
            "details": list(self.details),
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "times_seen": self.times_seen,
            "faceprints": len(self.faceprints),
            "household": self.household,
            "messages": [{k: m[k] for k in ("id", "text", "from", "created", "not_before")} for m in self.messages],
            "topics": [{k: t[k] for k in ("id", "text", "ask_on")} for t in self.topics],
        }


class PeopleStore:
    """The people file, kept readable only by the app."""

    def __init__(self, path: Path) -> None:
        """Use the people file at *path* (created when someone is first saved)."""
        self.path = path
        self._lock = threading.Lock()
        self._people: dict[str, Person] = {}
        self._matrix: NDArray[np.float32] = np.zeros((0, 128), dtype=np.float32)
        self._owners: list[str] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable people file %s: %s", self.path, exc)
            return
        for raw in payload.get("people") or []:
            try:
                person = Person(
                    id=str(raw["id"]),
                    name=str(raw.get("name") or ""),
                    details=[str(d) for d in raw.get("details") or []],
                    faceprints=[[float(x) for x in fp] for fp in raw.get("faceprints") or [] if len(fp) == 128],
                    first_seen=float(raw.get("first_seen") or 0),
                    last_seen=float(raw.get("last_seen") or 0),
                    times_seen=int(raw.get("times_seen") or 0),
                    household=raw.get("household") is True,
                    messages=[
                        {
                            "id": str(m["id"]),
                            "text": str(m["text"]),
                            "from": str(m.get("from") or ""),
                            "created": float(m.get("created") or 0),
                            "not_before": float(m.get("not_before") or 0),
                            "announced": m.get("announced") is True,
                        }
                        for m in raw.get("messages") or []
                    ],
                    topics=[
                        {
                            "id": str(t["id"]),
                            "text": str(t["text"]),
                            "ask_on": str(t["ask_on"]),
                            "created": float(t.get("created") or 0),
                        }
                        for t in raw.get("topics") or []
                    ],
                    briefed_on=str(raw.get("briefed_on") or ""),
                    asked_on=str(raw.get("asked_on") or ""),
                )
            except (KeyError, TypeError, ValueError):
                continue
            self._people[person.id] = person
        self._index()

    def _index(self) -> None:
        rows, owners = [], []
        for person in self._people.values():
            for fp in person.faceprints:
                rows.append(fp)
                owners.append(person.id)
        self._matrix = np.asarray(rows, dtype=np.float32).reshape(-1, 128)
        self._owners = owners

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "people": [p.__dict__ for p in self._people.values()]}
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        tmp.replace(self.path)
        self._index()

    def match(self, faceprint: NDArray[np.float32]) -> tuple[Person | None, float]:
        """Return the best-matching person (or None below the threshold) and how well they match.

        A person's score is the mean of their two closest faceprints (one lucky
        print in odd light doesn't make a match on its own).
        """
        person, score = self.closest(faceprint)
        return (person, score) if person is not None and score >= MATCH_THRESHOLD else (None, score)

    def closest(self, faceprint: NDArray[np.float32]) -> tuple[Person | None, float]:
        """Return the person who looks most like *faceprint*, however little, and their score."""
        with self._lock:
            if not self._owners:
                return None, 0.0
            sims = self._matrix @ faceprint
            best_id, best = None, -1.0
            for pid in dict.fromkeys(self._owners):
                mine = np.sort(sims[[i for i, o in enumerate(self._owners) if o == pid]])[::-1]
                score = float(mine[:2].mean()) if len(mine) > 1 else float(mine[0])
                if score > best:
                    best_id, best = pid, score
            return (self._people[best_id] if best_id else None), best

    def all(self) -> list[Person]:
        """Return everyone, most recently seen first."""
        with self._lock:
            return sorted(self._people.values(), key=lambda p: -p.last_seen)

    def get(self, person_id: str) -> Person | None:
        """Return one person."""
        with self._lock:
            return self._people.get(person_id)

    def find_by_name(self, name: str) -> Person | None:
        """Return the person with this name (any case), if there is exactly one."""
        wanted = name.strip().casefold()
        with self._lock:
            found = [p for p in self._people.values() if p.name.casefold() == wanted]
        return found[0] if len(found) == 1 else None

    def add(self, name: str, details: list[str], faceprints: list[NDArray[np.float32]]) -> Person:
        """Save someone new."""
        now = time.time()
        person = Person(
            id=uuid.uuid4().hex[:12],
            name=name.strip(),
            details=[d.strip() for d in details if d.strip()],
            faceprints=[[round(float(x), 5) for x in fp] for fp in faceprints[-MAX_FACEPRINTS:]],
            first_seen=now,
            last_seen=now,
            times_seen=1,
        )
        with self._lock:
            self._people[person.id] = person
            self._save()
        return person

    def update(
        self,
        person_id: str,
        *,
        name: str | None = None,
        add_details: list[str] | None = None,
        details: list[str] | None = None,
        faceprints: list[NDArray[np.float32]] | None = None,
        replace_faceprints: list[list[float]] | None = None,
        seen: bool = False,
    ) -> Person | None:
        """Change someone: name, details (added to, or replaced), more faceprints, seen now."""
        with self._lock:
            person = self._people.get(person_id)
            if person is None:
                return None
            before = (person.name, list(person.details), [list(fp) for fp in person.faceprints], person.last_seen)
            if name and name.strip():
                person.name = name.strip()
            if details is not None:
                person.details = [d.strip() for d in details if d.strip()]
            for d in add_details or []:
                if d.strip() and d.strip() not in person.details:
                    person.details.append(d.strip())
            if replace_faceprints is not None:
                person.faceprints = [list(fp) for fp in replace_faceprints]
            for fp in faceprints or []:
                person.faceprints.append([round(float(x), 5) for x in fp])
            while len(person.faceprints) > MAX_FACEPRINTS:
                # Full: drop the print most like the others, so a spread of angles and light is kept.
                arr = np.asarray(person.faceprints, dtype=np.float32)
                sims = arr @ arr.T
                np.fill_diagonal(sims, 0)
                person.faceprints.pop(int(np.argmax(sims.sum(axis=1)[:-1])))  # never the newest
            if seen:
                person.last_seen = time.time()
                person.times_seen += 1
            if before != (person.name, person.details, person.faceprints, person.last_seen):
                self._save()  # called for every photo of someone known: mostly nothing is new
            return person

    def edit(self, person_id: str, change: Callable[[Person], T]) -> T | None:
        """Let *change* alter one person's entry, and save it; None if they were forgotten meanwhile."""
        with self._lock:
            person = self._people.get(person_id)
            if person is None:
                return None
            result = change(person)
            self._save()
            return result

    def forget(self, person_id: str) -> bool:
        """Delete someone completely."""
        with self._lock:
            if self._people.pop(person_id, None) is None:
                return False
            self._save()
            return True

    def forget_all(self) -> int:
        """Delete everyone."""
        with self._lock:
            count = len(self._people)
            self._people.clear()
            self._save()
            return count


# ---------------------------------------------------------------- watching


FEW_DETAILS = 3  # fewer facts than this: Reachy still gets to know the person
GET_TO_KNOW = (
    "Now keep the conversation going: make friendly small talk to get to know them, one question at a time "
    "(what they do, what they enjoy, how they know the people here), and save what you learn with update_person."
)


def known_prompt(person: Person) -> str:
    """Return what the conversation is told when someone known comes into view."""
    about = "; ".join(person.details) if person.details else "nothing yet beyond their name"
    more = (
        f" You hardly know {person.name} yet: after the greeting, make friendly small talk to get to know them, "
        "one question at a time."
        if len(person.details) < FEW_DETAILS
        else ""
    )
    return (
        f"[System event: {person.name} is in front of you; you have met before. What you remember about them: "
        f"{about}. Greet them by name in a short, natural way, and use what you know when it fits.{more} If you "
        "learn something new and lasting about them, call update_person.]"
    )


STRANGER_PROMPT = (
    "[System event: someone you have not met is in front of you. Say hello and introduce yourself briefly, then "
    "with friendly small talk find out their name and a few basics about them (for example how they know the "
    "people here, what they do, what they enjoy). Ask one thing at a time and don't interrogate. As soon as you "
    "know their name, call remember_person with their name and what you learned. When you learn more later, "
    "call update_person.]"
)


def _unit(fp: NDArray[np.float32]) -> NDArray[np.float32]:
    """Return *fp* with length 1."""
    fp = np.asarray(fp, dtype=np.float32)
    unit: NDArray[np.float32] = (fp / (np.linalg.norm(fp) + 1e-9)).astype(np.float32)
    return unit


class FaceWatcher:
    """Checks the camera while the conversation runs and tells it who is there."""

    def __init__(
        self,
        engine_factory: Callable[[], FaceEngine],
        store: PeopleStore,
        get_frame: Callable[[], NDArray[np.uint8] | None],
        notify: Callable[[str], None],
        interval: float = CHECK_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Watch with *get_frame*; *notify* tells the conversation (called from the watcher's thread)."""
        self._engine_factory = engine_factory
        self._engine: FaceEngine | None = None
        self.store = store
        self._get_frame = get_frame
        self._notify = notify
        self._interval = interval
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.current: Person | None = None
        self._recent: deque[NDArray[np.float32]] = deque(maxlen=8)  # faceprints of the face in view now
        self._votes: deque[str | None] = deque(maxlen=VOTES)  # who each recent photo showed (None: unknown)
        self._unsure = 0
        self._stranger_frames = 0
        self._stranger_greeted_at = -math.inf
        self._last_face_at = -math.inf
        self._greeted: dict[str, float] = {}
        self._learned: dict[str, float] = {}  # when someone's faceprint was last added while watching
        self._studio_at = -math.inf
        self._stranger_at = -math.inf  # when someone unknown was last in a photo, also behind someone known
        self.error: str | None = None

    @property
    def stranger_near(self) -> bool:
        """Whether someone Reachy doesn't know is in view, also next to someone it does."""
        return self._clock() - self._stranger_at < GONE_AFTER_S

    def _look_at_others(self, faceprints: list[NDArray[np.float32] | None], now: float) -> None:
        """Note whether anyone besides the closest person is unknown (None: too small to tell, so unknown)."""
        if any(fp is None or self.store.match(fp)[0] is None for fp in faceprints):
            self._stranger_at = now

    @property
    def studio_helping(self) -> bool:
        """Whether Studio has been doing the face work lately."""
        return self._clock() - self._studio_at < STUDIO_HELPS_FOR_S

    def start(self) -> None:
        """Start watching on a thread of its own."""
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="face-watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop watching."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5)

    def _run(self) -> None:
        try:
            self._engine = self._engine_factory()
        except Exception as exc:  # noqa: BLE001 - no models, wrong models: face recognition just stays off
            self.error = f"Face recognition couldn't start: {exc}"
            logger.warning(self.error)
            return
        logger.info("Face recognition on")
        while not self._stop.wait(self._interval):
            if self.studio_helping:
                continue  # Studio takes the photos and does the work
            try:
                frame = self._get_frame()
                if frame is not None:
                    self.check(frame)
            except Exception:  # noqa: BLE001 - one bad frame mustn't end the watching
                logger.exception("Face check failed")

    def check(self, frame: NDArray[np.uint8]) -> None:
        """Look at one frame (also called directly by tests)."""
        engine = self._engine or self._engine_factory()
        self._engine = engine
        now = self._clock()
        found = sorted(engine.detect(frame), key=lambda f: -f.box[2] * f.box[3])
        faces = [f for f in found if min(f.box[2], f.box[3]) >= MIN_FACE_PX]
        face = faces[0] if faces else None  # the person closest to Reachy
        others = [f for f in found if f is not face]
        self._look_at_others(
            [engine.faceprint(frame, f) if f in faces else None for f in others[:MAX_OTHERS]]
            + [None] * (len(others) > MAX_OTHERS),
            now,
        )
        self._judge(None if face is None else engine.faceprint(frame, face), now)

    def seen_by_studio(self, found: list[tuple[tuple[float, float, float, float], NDArray[np.float32]]]) -> None:
        """Take what Studio found in a photo: (box, faceprint) for each face."""
        self._studio_at = self._clock()
        found = sorted(found, key=lambda item: -item[0][2] * item[0][3])
        big = [(box, fp) for box, fp in found if min(box[2], box[3]) >= MIN_FACE_PX]
        self._look_at_others(
            [_unit(fp) if min(box[2], box[3]) >= MIN_FACE_PX else None for box, fp in found[1 if big else 0 :]],
            self._studio_at,
        )
        if not big:
            self._judge(None, self._studio_at)
            return
        self._judge(_unit(big[0][1]), self._studio_at)

    def _judge(self, fp: NDArray[np.float32] | None, now: float) -> None:
        if fp is None:
            if now - self._last_face_at > GONE_AFTER_S:
                with self._lock:
                    self.current = None
                    self._recent.clear()
                    self._votes.clear()
                    self._unsure = 0
                    self._stranger_frames = 0
            return
        self._last_face_at = now
        person, score = self.store.closest(fp)
        sure = person is not None and score >= MATCH_THRESHOLD
        logger.debug("Face: closest %s (%.2f)", person.name if person else "nobody", score)
        self._votes.append(person.id if sure and person is not None else None)
        if sure and person is not None:
            self._unsure = 0
            if self._votes.count(person.id) >= VOTES_NEEDED or (self.current and self.current.id == person.id):
                self._on_known(person, fp, score, now)
            return
        if self.current is None:  # (one odd photo of someone recognised a moment ago doesn't make them a stranger)
            self._stranger_at = now
        if person is not None and score >= UNSURE_BELOW and self._unsure < UNSURE_FOR:
            self._unsure += 1
            return  # perhaps someone known, in poor light or at an angle: neither greeted nor "new" yet
        self._on_unknown(fp, now)  # (_unsure stays used up until they're recognised or gone)

    def _on_known(self, person: Person, fp: NDArray[np.float32], score: float, now: float) -> None:
        with self._lock:
            changed = self.current is None or self.current.id != person.id
            self.current = person
            if changed:
                self._recent.clear()
            self._recent.append(fp)
            self._stranger_frames = 0
        # A middling match is a new angle or new light: worth keeping, so the next one is surer.
        # When full, the most repetitive print makes room. Not at every photo: they'd all be the same view.
        extra = None
        if score < 0.6 and now - self._learned.get(person.id, -math.inf) >= LEARN_EVERY_S:
            self._learned[person.id] = now
            extra = [fp]
        last = self._greeted.get(person.id, -math.inf)
        greet = now - last > REGREET_AFTER_S
        updated = self.store.update(person.id, faceprints=extra, seen=greet) or person
        if greet:
            self._greeted[person.id] = now
            logger.info("Face recognition: %s is here (match %.2f)", updated.name, score)
            self._notify(known_prompt(updated))

    def _on_unknown(self, fp: NDArray[np.float32], now: float) -> None:
        with self._lock:
            same = bool(self._recent) and self.current is None and float(self._recent[-1] @ fp) >= SAME_STRANGER
            if not same:
                self._recent.clear()
                self._stranger_frames = 0
            self.current = None
            self._recent.append(fp)
            self._stranger_at = now
            self._stranger_frames += 1
            ready = self._stranger_frames >= STRANGER_FRAMES and now - self._stranger_greeted_at > STRANGER_REGREET_S
            if ready:
                self._stranger_greeted_at = now
        if ready:
            logger.info("Face recognition: someone new is here")
            self._notify(STRANGER_PROMPT)

    # ---------------------------------------------------------- used by the tools

    def remember(self, name: str, details: list[str], correction: bool = False) -> dict[str, Any]:
        """Save the person in front of Reachy now (or add to them, if that name is already known).

        If Reachy took them for someone else (it recognised "Bob" but they say they're
        Ana), *correction* says whether Bob's name was simply wrong (rename Bob) or Ana
        is another person (their face goes to Ana, new or known, not to Bob).
        """
        name = name.strip()
        if not name:
            return {"error": "A name is needed."}
        with self._lock:
            prints = list(self._recent)
            current = self.current
        if not prints:
            return {"error": "Nobody is in front of the camera right now; ask them to look at Reachy."}
        if current is not None and current.name.casefold() != name.casefold() and not correction:
            # Taken for the wrong person: this face belongs to *name*, not to current.
            self._take_back(current, prints)
            current = None
        target = current or self.store.find_by_name(name)
        if target is not None:
            person = self.store.update(
                target.id, name=name, add_details=details, faceprints=prints if current is None else None
            )
            if person is not None:
                with self._lock:
                    self.current = person
                self._greeted[person.id] = self._clock()
                known: dict[str, Any] = {
                    "ok": True,
                    "remembered": person.name,
                    "details": person.details,
                    "already_known": True,
                }
                if len(person.details) < FEW_DETAILS:
                    known["next"] = GET_TO_KNOW
                return known
        person = self.store.add(name, details, prints)
        with self._lock:
            self.current = person
            self._stranger_frames = 0
            self._stranger_at = -math.inf
        self._greeted[person.id] = self._clock()
        logger.info("Face recognition: remembered %s", person.name)
        new: dict[str, Any] = {"ok": True, "remembered": person.name, "details": person.details}
        if len(person.details) < FEW_DETAILS:
            new["next"] = GET_TO_KNOW
        return new

    def _take_back(self, wrong: Person, prints: list[NDArray[np.float32]]) -> None:
        """Remove from *wrong* the faceprints that were really someone else's."""
        mine = [fp for fp in wrong.faceprints if not any(float(np.dot(fp, p)) > 0.98 for p in prints)]
        if len(mine) < len(wrong.faceprints) and mine:
            self.store.update(wrong.id, replace_faceprints=mine)
        with self._lock:
            self.current = None

    def add_details(self, details: list[str], name: str | None = None) -> dict[str, Any]:
        """Add what Reachy learned about someone: the person in view, or *name*."""
        with self._lock:
            current = self.current
        target = self.store.find_by_name(name) if name else current
        if target is None:
            return {"error": "I don't know who that is yet: learn their name and use remember_person first."}
        person = self.store.update(target.id, add_details=details)
        return {
            "ok": True,
            "person": person.name if person else target.name,
            "details": person.details if person else [],
        }

    def forget_detail(self, query: str, name: str | None = None) -> dict[str, Any]:
        """Remove what Reachy remembers about someone that contains *query*: the person in view, or *name*."""
        with self._lock:
            current = self.current
        target = self.store.find_by_name(name) if name else current
        if target is None:
            return {"error": "I don't know who that is."}
        q = query.strip().lower()
        gone = [d for d in target.details if q and q in d.lower()]
        if not gone:
            return {"error": f'Nothing about {target.name} matched "{query}"; nothing was forgotten.'}
        self.store.update(target.id, details=[d for d in target.details if d not in gone])
        return {"ok": True, "person": target.name, "forgotten": gone}

    def forget(self, name: str | None = None) -> dict[str, Any]:
        """Forget the person in view, or *name*, completely."""
        with self._lock:
            current = self.current
        target = self.store.find_by_name(name) if name else current
        if target is None:
            return {"error": "I don't know who to forget."}
        self.store.forget(target.id)
        with self._lock:
            if self.current is not None and self.current.id == target.id:
                self.current = None
            self._recent.clear()
        return {"ok": True, "forgotten": target.name}


_stores: dict[str, PeopleStore] = {}
_stores_lock = threading.Lock()


def get_store(instance_path: str | Path | None) -> PeopleStore | None:
    """Return the one people store for this instance (the watcher and Studio's list share it)."""
    folder = faces_dir(instance_path)
    if folder is None:
        return None
    key = str(folder)
    with _stores_lock:
        if key not in _stores:
            _stores[key] = PeopleStore(folder / PEOPLE_FILE)
        return _stores[key]
