"""Detect swipe trials without movement in the correct direction."""

from __future__ import annotations

import numpy as np

from ..core.config import MIRROR_LEFT_TRAJECTORY
from ..core.dataset import Sample
from ..core.features import PALM, to_aspect

MIN_SWIPE = 1.25  # recommended threshold, in hand sizes
DIRECTION = {"swipe_left": -1, "swipe_right": 1}  # right hand, mirror view
TIPS = [8, 12, 16, 20]  # fingertips (without the thumb)


def swipe_motion(s: Sample) -> float:
    """Largest displacement of the palm or fingers toward the gesture, measured from the first
    frame, in hand sizes. Fingers are included to count a flick of the wrist alone.
    Returns nan for gestures without a direction."""
    if s.label not in DIRECTION:
        return float("nan")
    sign = DIRECTION[s.label]
    if s.hand == "Left" and MIRROR_LEFT_TRAJECTORY:
        sign = -sign
    w = to_aspect(s.landmarks, s.aspect, s.mirrored)
    size = max(float(np.linalg.norm(w[:, 9, :2] - w[:, 0, :2], axis=1).mean()), 1e-4)
    moves = [sign * (x - x[0]) for x in (w[:, p, 0].mean(axis=1) for p in (PALM, TIPS))]
    return float(np.max(moves)) / size


def find_outliers(samples: list[Sample], min_swipe: float | None) -> np.ndarray:
    """Mask of swipe trials with movement smaller than min_swipe (None = filter disabled)."""
    if min_swipe is None:
        return np.zeros(len(samples), bool)
    return np.array([swipe_motion(s) < min_swipe for s in samples], bool)


def random_outliers(samples: list[Sample], mask: np.ndarray, seed: int = 0) -> np.ndarray:
    """Control sample: a mask of as many random good trials as in `mask`, from the same
    sessions and gestures."""
    rng = np.random.default_rng(seed)
    keys = np.array([f"{s.session}/{s.label}" for s in samples])
    out = np.zeros(len(samples), bool)
    for k in np.unique(keys[mask]):
        good = np.flatnonzero((keys == k) & ~mask)
        n = min(int((mask & (keys == k)).sum()), len(good))
        out[rng.choice(good, n, replace=False)] = True
    return out
