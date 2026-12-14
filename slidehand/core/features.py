"""Zamiana sekwencji landmarków na wektor cech (wspólne dla treningu i dema).

Próbka = sekwencja F kolejnych klatek (F, 21, 3), przepróbkowana (po indeksie klatki)
do WINDOW_FRAMES klatek. Cechy:
  * kształt dłoni w każdej klatce: landmarki względem nadgarstka, podzielone przez
    rozmiar dłoni; dla lewej ręki oś X jest odbijana -> jeden model dla obu rąk,
  * trajektoria środka dłoni względem ostatniej klatki (dla lewej ręki odbijana,
    jeśli MIRROR_LEFT_TRAJECTORY - kierunek liczony względem ręki).
Współrzędne są sprowadzane do widoku lustrzanego ("jak w lustrze", perspektywa
użytkownika) niezależnie od tego, czy obraz z kamery był odbijany.
"""

from __future__ import annotations

import numpy as np

from .config import MIRROR_LEFT_TRAJECTORY, WINDOW_FRAMES

PALM = [0, 5, 9, 13, 17]
FEATURE_VERSION = 3


def to_aspect(lms: np.ndarray, aspect: float, mirrored: bool = True) -> np.ndarray:
    """Współrzędne MediaPipe x,y są znormalizowane osobno do szerokości i wysokości.
    Mnożymy x przez (w/h), żeby obie osie miały tę samą skalę. Dla obrazu nieodbitego
    odwracamy oś X, żeby cechy zawsze odpowiadały widokowi lustrzanemu."""
    out = np.array(lms, dtype=np.float32, copy=True)
    out[..., 0] *= aspect if mirrored else -aspect
    out[..., 2] *= aspect  # z ma skalę zbliżoną do x
    return out


def resample_frames(lms: np.ndarray, n: int = WINDOW_FRAMES) -> np.ndarray:
    """Interpolacja liniowa sekwencji (F, 21, 3) do n klatek (po indeksie klatki)."""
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
    """Surowe landmarki (F, 21, 3) z MediaPipe -> wektor cech. rng != None -> augmentacja."""
    win = resample_frames(to_aspect(lms, aspect, mirrored), n)
    if rng is not None:
        win = augment_window(win, rng)
    return window_features(win, side)


def window_features(win: np.ndarray, side: str) -> np.ndarray:
    """win: (n, 21, 3) w układzie po to_aspect. Zwraca wektor cech 1D."""
    wrist = win[:, 0:1, :]
    rel = win - wrist
    size = np.linalg.norm(
        rel[:, 9, :2], axis=1
    )  # nadgarstek -> nasada palca środkowego
    size = np.maximum(size, 1e-4)
    shape = rel / size[:, None, None]
    if side == "Left":
        shape[..., 0] *= -1

    center = win[:, PALM, :2].mean(axis=1)  # (n, 2)
    traj = (center - center[-1]) / max(float(size.mean()), 1e-4)
    if side == "Left" and MIRROR_LEFT_TRAJECTORY:
        traj[:, 0] *= -1

    return np.concatenate([shape.reshape(-1), traj.reshape(-1)]).astype(np.float32)


def feature_dim(n: int = WINDOW_FRAMES) -> int:
    return n * 21 * 3 + n * 2


def augment_window(
    win: np.ndarray,
    rng: np.random.Generator,
    max_rot_deg: float = 15.0,
    noise: float = 0.003,
    traj_scale=(0.75, 1.3),
) -> np.ndarray:
    """Losowy obrót w płaszczyźnie obrazu, zmiana amplitudy ruchu i szum."""
    w = win.copy()
    c = w[-1, PALM, :2].mean(axis=0)
    a = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
    w[..., :2] = (w[..., :2] - c) @ R.T + c
    # amplituda trajektorii
    centers = w[:, PALM, :2].mean(axis=1, keepdims=True)
    k = rng.uniform(*traj_scale)
    w[..., :2] += (centers - centers[-1:]) * (k - 1)
    w += rng.normal(0, noise, size=w.shape).astype(np.float32)
    return w
