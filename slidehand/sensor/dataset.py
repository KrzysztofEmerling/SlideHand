"""Save and load sessions from the device (data/sensor), labeled by the camera.

Structure:
    data/sensor/<session>/meta.json
    data/sensor/<session>/samples.npz   labeled windows (overwritten after each trial)
        values     (N, Tmax, C) float32, padded with NaN - device readings
        times      (N, Tmax)    float64, s from the start of the camera window (may be < 0 due to the margin)
        labels     (N,)         gesture id (from the camera model or "none")
        proba      (N,)         camera model confidence for the label (none: 1 - max p(gesture))
        start      (N,)         start of the camera window, s from session start
        duration   (N,)         length of the camera window [s]
        landmarks  (N, F, 21, 3) landmark window from the camera (teacher), F = model seq_frames
    data/sensor/<session>/stream.npz    the entire session stream (for re-cutting windows)
        times (T,) s from session start, values (T, C)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.config import SENSOR_DIR


@dataclass
class SensorSample:
    values: np.ndarray  # (T, C)
    times: np.ndarray  # (T,)
    label: str
    proba: float
    start: float
    duration: float
    landmarks: np.ndarray  # (F, 21, 3)
    session: str = ""


def save_samples(path: Path, samples: list[SensorSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not samples:
        path.unlink(missing_ok=True)
        return
    n = len(samples)
    tmax = max(max(len(s.times) for s in samples), 1)
    c = max(s.values.shape[1] for s in samples)
    vals = np.full((n, tmax, c), np.nan, np.float32)
    times = np.full((n, tmax), np.nan, np.float64)
    for i, s in enumerate(samples):
        vals[i, : len(s.times), : s.values.shape[1]] = s.values
        times[i, : len(s.times)] = s.times
    np.savez_compressed(
        path,
        values=vals,
        times=times,
        labels=np.array([s.label for s in samples]),
        proba=np.array([s.proba for s in samples], np.float32),
        start=np.array([s.start for s in samples]),
        duration=np.array([s.duration for s in samples]),
        landmarks=np.stack([s.landmarks for s in samples]).astype(np.float32),
    )


def load_samples(path: Path, session: str = "") -> list[SensorSample]:
    d = np.load(path, allow_pickle=False)
    out = []
    for i in range(len(d["labels"])):
        valid = ~np.isnan(d["times"][i])
        out.append(
            SensorSample(
                d["values"][i][valid],
                d["times"][i][valid],
                str(d["labels"][i]),
                float(d["proba"][i]),
                float(d["start"][i]),
                float(d["duration"][i]),
                d["landmarks"][i],
                session,
            )
        )
    return out


def load_all_sensor(sensor_dir: Path = SENSOR_DIR) -> list[SensorSample]:
    samples = []
    for sess in sorted(p for p in Path(sensor_dir).iterdir() if p.is_dir()):
        f = sess / "samples.npz"
        if f.exists():
            samples += load_samples(f, sess.name)
    return samples


def save_stream(path: Path, times: np.ndarray, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, times=times, values=values)


def load_stream(path: Path) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(path, allow_pickle=False)
    return d["times"], d["values"]
