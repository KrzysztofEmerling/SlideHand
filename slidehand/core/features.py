
"""Convert landmark sequences into a feature vector (shared by training and demo).

A sample is a sequence of F consecutive frames (F, 21, 3), resampled (by frame index)
to WINDOW_FRAMES frames. Features:
  * hand shape in each frame: landmarks relative to the wrist, divided by
    hand size; for the left hand, the X axis is mirrored -> one model for both hands,
  * palm center trajectory relative to the last frame (mirrored for the left hand
    if MIRROR_LEFT_TRAJECTORY - direction is calculated relative to the hand).
Coordinates are converted to a mirrored view ("as in a mirror", the user's perspective)
regardless of whether the camera image was mirrored.
"""

from __future__ import annotations

import numpy as np

from .config import MIRROR_LEFT_TRAJECTORY, WINDOW_FRAMES

PALM = [0, 5, 9, 13, 17]
FEATURE_VERSION = 3


def to_aspect(lms: np.ndarray, aspect: float, mirrored: bool = True) -> np.ndarray:
    """MediaPipe x,y coordinates are normalized separately to image width and height.
    Multiply x by (w/h) so both axes have the same scale. For an unmirrored image,
    reverse the X axis so features always correspond to the mirrored view."""
    out = np.array(lms, dtype=np.float32, copy=True)
    out[..., 0] *= aspect if mirrored else -aspect
    out[..., 2] *= aspect  # z has a scale similar to x
    return out


def resample_frames(lms: np.ndarray, n: int = WINDOW_FRAMES) -> np.ndarray:
    """Linearly interpolate a sequence (F, 21, 3) to n frames (by frame index)."""
    F = len(lms)
    src = np.arange(F, dtype=np.float64)
    tq = np.linspace(0, F - 1, n)
    flat = lms.reshape(F, -1)
    out = np.empty((n, flat.shape[1]), dtype=np.float32)
    for j in range(flat.shape[1]):
        out[:, j] = np.interp(tq, src, flat[:, j])
    return out.reshape(n, 21, 3)


def sequence_features(
    lms: np.ndarray,
    side: str,
    aspect: float,
    mirrored: bool = True,
    n: int = WINDOW_FRAMES,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Raw MediaPipe landmarks (F, 21, 3) -> feature vector. rng != None -> augmentation."""
    win = resample_frames(to_aspect(lms, aspect, mirrored), n)
    if rng is not None:
        win = augment_window(win, rng)
    return window_features(win, side)


def sequence_frame_features(
    lms: np.ndarray,
    side: str,
    aspect: float,
    mirrored: bool = True,
    n: int = WINDOW_FRAMES,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Raw MediaPipe landmarks (F, 21, 3) -> per-frame features (n, 65). rng != None -> augmentation."""
    win = resample_frames(to_aspect(lms, aspect, mirrored), n)
    if rng is not None:
        win = augment_window(win, rng)
    return window_sequence_features(win, side)


def window_sequence_features(win: np.ndarray, side: str) -> np.ndarray:
    """win: (n, 21, 3) in the coordinate system after to_aspect.
    Returns (n, 65): per frame [hand shape (63), palm center trajectory (2)]."""
    wrist = win[:, 0:1, :]
    rel = win - wrist
    size = np.linalg.norm(
        rel[:, 9, :2], axis=1
    )  # wrist -> base of middle finger
    size = np.maximum(size, 1e-4)
    shape = rel / size[:, None, None]
    if side == "Left":
        shape[..., 0] *= -1

    center = win[:, PALM, :2].mean(axis=1)  # (n, 2)
    traj = (center - center[-1]) / max(float(size.mean()), 1e-4)
    if side == "Left" and MIRROR_LEFT_TRAJECTORY:
        traj[:, 0] *= -1

    return np.concatenate([shape.reshape(len(win), -1), traj], axis=1).astype(np.float32)


def window_features(win: np.ndarray, side: str) -> np.ndarray:
    """win: (n, 21, 3) in the coordinate system after to_aspect. Returns a 1D feature vector."""
    seq = window_sequence_features(win, side)
    return np.concatenate([seq[:, :-2].reshape(-1), seq[:, -2:].reshape(-1)]).astype(
        np.float32
    )


def frame_feature_dim() -> int:
    return 21 * 3 + 2


def feature_dim(n: int = WINDOW_FRAMES) -> int:
    return n * 21 * 3 + n * 2


def augment_window(
    win: np.ndarray,
    rng: np.random.Generator,
    max_rot_deg: float = 15.0,
    noise: float = 0.003,
    traj_scale=(0.75, 1.3),
) -> np.ndarray:
    """Random in-plane rotation, movement amplitude scaling, and noise."""
    w = win.copy()
    c = w[-1, PALM, :2].mean(axis=0)
    a = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
    w[..., :2] = (w[..., :2] - c) @ R.T + c
    # trajectory amplitude
    centers = w[:, PALM, :2].mean(axis=1, keepdims=True)
    k = rng.uniform(*traj_scale)
    w[..., :2] += (centers - centers[-1:]) * (k - 1)
    w += rng.normal(0, noise, size=w.shape).astype(np.float32)
    return w
