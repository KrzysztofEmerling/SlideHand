"""Rozszerzanie danych o kopie prób obrócone w 3D (domyślnie do 3deg wokół osi X i Y).

Obrót jest stosowany do całej sekwencji naraz, wokół stałego punktu (średni środek dłoni),
więc kształt i trajektoria ruchu obracają się spójnie. Osie (układ obrazu MediaPipe):
    x - poziomo (obrót wokół X = pochylenie dłoni do/od kamery w pionie),
    y - pionowo (obrót wokół Y = skręt dłoni w lewo/prawo),
    z - głębia (obrót wokół Z = obrót w płaszczyźnie obrazu).

Kopie dostają tę samą sesję co oryginał, więc przy walidacji po sesjach nie "przeciekają"
do zbioru testowego. Rozszerzaj tylko zbiór treningowy (np. w każdym foldzie osobno).
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np

from ..core.dataset import Sample
from ..core.features import PALM

_AXIS = {"x": 0, "y": 1, "z": 2}


def rotation_matrix(angles_deg: dict[str, float]) -> np.ndarray:
    """Złożenie obrotów wokół podanych osi, np. {"x": 2.0, "y": -1.5}."""
    R = np.eye(3)
    for axis, deg in angles_deg.items():
        a = np.deg2rad(deg)
        c, s = np.cos(a), np.sin(a)
        i = _AXIS[axis]
        j, k = [n for n in range(3) if n != i]
        Ri = np.eye(3)
        Ri[j, j], Ri[j, k], Ri[k, j], Ri[k, k] = c, -s, s, c
        R = Ri @ R
    return R


def rotate_sample(s: Sample, angles_deg: dict[str, float]) -> Sample:
    """Zwraca kopię próby obróconej o podane kąty (w stopniach)."""
    scale = np.array(
        [s.aspect, 1.0, s.aspect], dtype=np.float64
    )  # x,z do skali osi y (jak to_aspect)
    p = s.landmarks.astype(np.float64) * scale
    center = p[:, PALM].mean(axis=(0, 1))
    p = (p - center) @ rotation_matrix(angles_deg).T + center
    return replace(s, landmarks=(p / scale).astype(np.float32))


def rotation_angles(
    mode: str = "random",
    max_deg: float = 3.0,
    axes=("x", "y"),
    copies: int = 4,
    rng: np.random.Generator | None = None,
) -> list[dict[str, float]]:
    """Kąty obrotów dla kopii jednej próby.
    mode="random" - `copies` zestawów, kąt każdej osi losowany z [-max_deg, max_deg],
    mode="grid"   - wszystkie kombinacje {-max_deg, 0, +max_deg} bez (0, 0) - dla 2 osi 8 kopii."""
    if mode == "grid":
        combos = [
            c
            for c in itertools.product((-max_deg, 0.0, max_deg), repeat=len(axes))
            if any(c)
        ]
    elif mode == "random":
        combos = (rng or np.random.default_rng()).uniform(
            -max_deg, max_deg, size=(copies, len(axes))
        )
    else:
        raise ValueError(f"Nieznany tryb: {mode}")
    return [dict(zip(axes, map(float, c))) for c in combos]


def expand_samples(
    samples: list[Sample],
    max_deg: float = 3.0,
    axes=("x", "y"),
    copies: int = 4,
    mode: str = "random",
    include_original: bool = True,
    seed: int = 0,
) -> list[Sample]:
    """Rozszerza listę prób o obrócone kopie (patrz rotation_angles)."""
    rng = np.random.default_rng(seed)
    out = list(samples) if include_original else []
    for s in samples:
        out += [
            rotate_sample(s, a)
            for a in rotation_angles(mode, max_deg, axes, copies, rng)
        ]
    return out
