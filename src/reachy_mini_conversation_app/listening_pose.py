"""How Reachy shows that it isn't listening: head down, antennas folded, still (local-first fork)."""

from __future__ import annotations
import math
from typing import Any
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from reachy_mini.utils import create_head_pose
from reachy_mini.motion.move import Move


UP = np.array([-0.1745, 0.1745])  # the antennas' neutral place, as in moves.py
FOLDED = np.array([-2.7, 2.7])  # nearly as in the sleep pose
HEAD_DOWN_DEG = 18.0
MOVE_S = 2.0


class FoldMove(Move):  # type: ignore[misc]
    """Fold down and stay (*down*), or unfold and end."""

    def __init__(self, down: bool) -> None:
        """Choose the direction."""
        self._down = down

    @property
    def duration(self) -> float:
        """Folded: until the queue is cleared."""
        return math.inf if self._down else MOVE_S

    def evaluate(self, t: float) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float | None]:
        """Return the head pose and antennas at *t*."""
        u = min(max(t / MOVE_S, 0.0), 1.0)
        amount = u * u * u * (10 - 15 * u + 6 * u * u)
        if not self._down:
            amount = 1.0 - amount
        head = create_head_pose(0, 0, 0, 0, HEAD_DOWN_DEG * amount, 0, degrees=True)
        return head, UP + (FOLDED - UP) * amount, 0.0


def pose_mover(movement_manager: Any) -> Callable[[bool], None]:
    """Return what Listening calls to take the pose (True) and to leave it (False)."""
    followed = False

    def change(paused: bool) -> None:
        nonlocal followed
        if paused:
            followed = bool(getattr(movement_manager, "_head_tracking", False))
            movement_manager.set_head_tracking(False)  # it works with the camera
        movement_manager.clear_move_queue()
        movement_manager.queue_move(FoldMove(down=paused))
        if not paused and followed:
            movement_manager.set_head_tracking(True)

    return change
