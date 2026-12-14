"""Wykrywanie prób swipe bez ruchu we właściwą stronę."""

from __future__ import annotations

import numpy as np

from ..core.config import MIRROR_LEFT_TRAJECTORY
from ..core.dataset import Sample
from ..core.features import PALM, to_aspect

MIN_SWIPE = 1.25  # zalecany próg, w rozmiarach dłoni
DIRECTION = {"swipe_left": -1, "swipe_right": 1}  # prawa ręka, widok lustrzany
TIPS = [8, 12, 16, 20]  # końce palców (bez kciuka)


def swipe_motion(s: Sample) -> float:
    """Największe przesunięcie dłoni lub palców w stronę gestu, liczone od pierwszej klatki,
    w rozmiarach dłoni. Palce są uwzględnione, żeby zaliczyć machnięcie samym nadgarstkiem.
    Dla gestów bez kierunku zwraca nan."""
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
    """Maska prób swipe z ruchem mniejszym niż min_swipe (None = filtr wyłączony)."""
    if min_swipe is None:
        return np.zeros(len(samples), bool)
    return np.array([swipe_motion(s) < min_swipe for s in samples], bool)


def random_outliers(samples: list[Sample], mask: np.ndarray, seed: int = 0) -> np.ndarray:
    """Próba kontrolna: maska tylu samo losowych dobrych prób co w `mask`, z tych samych
    sesji i gestów."""
    rng = np.random.default_rng(seed)
    keys = np.array([f"{s.session}/{s.label}" for s in samples])
    out = np.zeros(len(samples), bool)
    for k in np.unique(keys[mask]):
        good = np.flatnonzero((keys == k) & ~mask)
        n = min(int((mask & (keys == k)).sum()), len(good))
        out[rng.choice(good, n, replace=False)] = True
    return out
