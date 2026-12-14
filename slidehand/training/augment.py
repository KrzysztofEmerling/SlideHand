"""Expand the dataset with copies of samples rotated in 3D (by default, up to 3deg around the X and Y axes).

The rotation is applied to the entire sequence at once, around a fixed point (the mean palm center),
so the shape and motion trajectory rotate consistently. Axes (MediaPipe image coordinate system):
    x - horizontal (rotation around X = tilting the hand toward/away from the camera vertically),
    y - vertical (rotation around Y = turning the hand left/right),
    z - depth (rotation around Z = rotation in the image plane).

Copies receive the same session as the original, so during session-based validation they do not "leak"
into the test set. Expand only the training set (e.g. separately in each fold).
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np

from ..core.dataset import Sample
from ..core.features import PALM

_AXIS = {"x": 0, "y": 1, "z": 2}


def rotation_matrix(angles_deg: dict[str, float]) -> np.ndarray:
    """Combine rotations around the specified axes, e.g. {"x": 2.0, "y": -1.5}."""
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
    """Return a copy of the sample rotated by the specified angles (in degrees)."""
    scale = np.array(
        [s.aspect, 1.0, s.aspect], dtype=np.float64
    )  # x,z scaled to the y-axis (as in to_aspect)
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
    """Angles for sample copies.
    mode="random" - `copies` sets, with each axis angle sampled from [-max_deg, max_deg],
    mode="grid"   - all combinations of {-max_deg, 0, +max_deg} excluding (0, 0) - 8 copies for 2 axes."""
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
        raise ValueError(f"Unknown mode: {mode}")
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
    """Expand the sample list with rotated copies (see rotation_angles)."""
    rng = np.random.default_rng(seed)
    out = list(samples) if include_original else []
    for s in samples:
        out += [
            rotate_sample(s, a)
            for a in rotation_angles(mode, max_deg, axes, copies, rng)
        ]
    return out
