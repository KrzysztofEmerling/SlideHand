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
    data/sensor/<session>/stream.npz    the entire session stream (raw TCP readings for training)
        times            (T,)   s from session start
        values           (T, C) device readings
        markers          (M,)   s from session start, every 0.5 s (including 0)
        gesture_times    (E,)   s from session start - moment the camera model triggered a gesture
        gesture_labels   (E,)   gesture id
        gesture_proba    (E,)   camera model confidence
        gesture_starts   (E,)   s - start of the camera window that triggered the gesture
        gesture_durations (E,)  s - length of that camera window
    Older stream files contain only times and values; load_recording fills the rest with empty arrays.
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


def _stream_files(session_dir: Path) -> list[Path]:
    """stream.npz, stream_2.npz, ... in recording order."""
    files = list(session_dir.glob("stream*.npz"))

    def part(p: Path) -> int:
        return int(p.stem.split("_")[1]) if "_" in p.stem else 1

    return sorted(files, key=part)


@dataclass
class SensorRecording:
    """A continuous recording from one stream.npz file (one part of a session)."""

    times: np.ndarray  # (T,) s from session start
    values: np.ndarray  # (T, C)
    markers: np.ndarray  # (M,) s from session start
    gesture_times: np.ndarray  # (E,) s from session start
    gesture_labels: list[str]  # (E,)
    gesture_proba: np.ndarray  # (E,)
    gesture_starts: np.ndarray  # (E,) s from session start
    gesture_durations: np.ndarray  # (E,) s
    session: str = ""


def save_stream(
    path: Path,
    times: np.ndarray,
    values: np.ndarray,
    markers=None,
    gesture_times=None,
    gesture_labels=None,
    gesture_proba=None,
    gesture_starts=None,
    gesture_durations=None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    empty = np.zeros(0, np.float64)
    np.savez_compressed(
        path,
        times=np.asarray(times, np.float64),
        values=np.asarray(values, np.float32),
        markers=empty if markers is None else np.asarray(markers, np.float64),
        gesture_times=empty if gesture_times is None else np.asarray(gesture_times, np.float64),
        gesture_labels=np.asarray([] if gesture_labels is None else gesture_labels, str),
        gesture_proba=empty if gesture_proba is None else np.asarray(gesture_proba, np.float32),
        gesture_starts=empty if gesture_starts is None else np.asarray(gesture_starts, np.float64),
        gesture_durations=(
            empty if gesture_durations is None else np.asarray(gesture_durations, np.float64)
        ),
    )


def load_stream(path: Path) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(path, allow_pickle=False)
    return d["times"], d["values"]


def load_recording(path: Path, session: str = "") -> SensorRecording:
    """Load one stream.npz (also older files without markers/gestures)."""
    d = np.load(path, allow_pickle=False)
    empty = np.zeros(0, np.float64)

    def get(name, default):
        return d[name] if name in d.files else default

    labels = get("gesture_labels", np.asarray([], str))
    return SensorRecording(
        times=d["times"],
        values=d["values"],
        markers=get("markers", empty),
        gesture_times=get("gesture_times", empty),
        gesture_labels=[str(x) for x in labels],
        gesture_proba=get("gesture_proba", empty),
        gesture_starts=get("gesture_starts", empty),
        gesture_durations=get("gesture_durations", empty),
        session=session or path.parent.name,
    )


def load_recording_parts(session_dir: Path) -> list[SensorRecording]:
    """All stream files of a session in recording order."""
    return [
        load_recording(f, Path(session_dir).name) for f in _stream_files(Path(session_dir))
    ]


def load_recordings(sensor_dir: Path = SENSOR_DIR, sessions=None) -> list[SensorRecording]:
    """Continuous recordings from data/sensor (all sessions or selected names)."""
    root = Path(sensor_dir)
    if not root.exists():
        return []
    if sessions is None:
        dirs = sorted(p for p in root.iterdir() if p.is_dir())
    elif isinstance(sessions, (str, Path)):
        dirs = [root / sessions]
    else:
        dirs = [root / s for s in sessions]
    out = []
    for d in dirs:
        if d.is_dir():
            out += load_recording_parts(d)
    return out
