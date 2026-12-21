"""Build training datasets from continuous sensor sessions (data/sensor).

Two views of the same recordings are available:
  * continuous: each session as a padded sequence (N, Tmax, C) with a class label for
    every reading (gesture labels cover the camera window saved with the event, the
    rest is "none") - for sequence models (Conv1D/GRU/...) or per-reading models,
  * window: fixed-length windows of readings (200 by default) extracted from the
    stream, each with one label - the label of the gesture overlapping the window
    (or "none" when no gesture overlaps it).

Both views return a dict with `classes` and integer class indices (`y_idx`), plus
string labels (`y`) consistent with the rest of the project.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.config import SENSOR_WINDOW_READINGS, load_gestures
from .dataset import SensorRecording, load_recordings


@dataclass(frozen=True)
class GestureInterval:
    start: float  # s from session start
    end: float  # s from session start
    label: str


def _default_classes(extra=()) -> list[str]:
    gestures, _ = load_gestures()
    classes = [g.id for g in gestures]
    for label in extra:
        if label not in classes:
            classes.append(label)
    return classes


def _gesture_intervals(recording: SensorRecording) -> list[GestureInterval]:
    """Camera gesture windows translated to time intervals of the sensor stream."""
    out = []
    for i, label in enumerate(recording.gesture_labels):
        if i >= len(recording.gesture_times):
            continue
        t = float(recording.gesture_times[i])
        if i < len(recording.gesture_starts) and np.isfinite(recording.gesture_starts[i]):
            start = float(recording.gesture_starts[i])
        else:
            start = t
        dur = 0.0
        if i < len(recording.gesture_durations) and np.isfinite(
            recording.gesture_durations[i]
        ):
            dur = max(0.0, float(recording.gesture_durations[i]))
        out.append(GestureInterval(start, start + dur, str(label)))
    return out


def continuous_labels(
    recording: SensorRecording,
    classes: list[str] | None = None,
    default_label: str = "none",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (label names, class indices) for every reading in the recording."""
    extra = [iv.label for iv in _gesture_intervals(recording)] + [default_label]
    classes = _default_classes(extra) if classes is None else list(classes)
    for label in extra:
        if label not in classes:
            classes.append(label)
    index = {c: i for i, c in enumerate(classes)}

    names = np.full(len(recording.times), default_label, dtype=object)
    for iv in _gesture_intervals(recording):
        mask = (recording.times >= iv.start) & (recording.times <= iv.end)
        if not mask.any():
            # point event / no reading exactly inside the interval -> nearest reading
            if len(recording.times):
                k = int(np.searchsorted(recording.times, iv.start))
                k = min(max(k, 0), len(recording.times) - 1)
                names[k] = iv.label
            continue
        names[mask] = iv.label
    y_idx = np.array([index[str(x)] for x in names], dtype=np.int32)
    return names.astype(str), y_idx


def build_continuous_dataset(
    recordings: list[SensorRecording] | None = None,
    classes: list[str] | None = None,
    default_label: str = "none",
    pad_value: float = 0.0,
) -> dict:
    """Padded continuous sessions for sequence modelling.

    Returns:
        X       (N, Tmax, C) float32 - device readings, padded with pad_value
        y       (N, Tmax) str - label for each reading ("" outside mask)
        y_idx   (N, Tmax) int32 - class index per reading (-1 outside mask)
        mask    (N, Tmax) bool - True for real readings (False for padding)
        times   (N, Tmax) float64 - reading times [s], NaN for padding
        lengths (N,) int - number of readings in each recording
        sessions (N,) str
        classes list[str]
    """
    if recordings is None:
        recordings = load_recordings()
    recordings = [r for r in recordings if len(r.times) > 0]
    if not recordings:
        raise ValueError("No sensor recordings in data/sensor - record a session first")

    all_events = [
        iv.label for r in recordings for iv in _gesture_intervals(r)
    ]
    classes = (
        _default_classes(all_events + [default_label])
        if classes is None
        else list(classes)
    )
    for label in all_events + [default_label]:
        if label not in classes:
            classes.append(label)

    n = len(recordings)
    tmax = max(len(r.times) for r in recordings)
    c = recordings[0].values.shape[1]
    max_len = max(len(x) for x in classes)
    X = np.full((n, tmax, c), pad_value, np.float32)
    y = np.full((n, tmax), "", dtype=f"<U{max_len}")
    y_idx = np.full((n, tmax), -1, np.int32)
    mask = np.zeros((n, tmax), bool)
    times = np.full((n, tmax), np.nan, np.float64)
    lengths = np.zeros(n, np.int32)
    for i, rec in enumerate(recordings):
        t = len(rec.times)
        names, idx = continuous_labels(rec, classes, default_label)
        X[i, :t] = rec.values
        y[i, :t] = names
        y_idx[i, :t] = idx
        times[i, :t] = rec.times
        mask[i, :t] = True
        lengths[i] = t
    return {
        "X": X,
        "y": y,
        "y_idx": y_idx,
        "mask": mask,
        "times": times,
        "lengths": lengths,
        "sessions": [r.session for r in recordings],
        "classes": classes,
    }


def _event_index_ranges(rec: SensorRecording) -> list[tuple[int, int, str]]:
    """Gesture intervals as reading index ranges [i0, i1)."""
    t = len(rec.times)
    if t == 0:
        return []
    out = []
    for iv in _gesture_intervals(rec):
        i0 = int(np.searchsorted(rec.times, iv.start, side="left"))
        i1 = int(np.searchsorted(rec.times, iv.end, side="right"))
        if i1 <= i0:
            k = int(np.searchsorted(rec.times, iv.start))
            k = min(max(k, 0), t - 1)
            i0, i1 = k, k + 1
        i0, i1 = max(0, min(t, i0)), max(0, min(t, i1))
        if i1 > i0:
            out.append((i0, i1, iv.label))
    return out


def build_window_dataset(
    recordings: list[SensorRecording] | None = None,
    window: int = SENSOR_WINDOW_READINGS,
    stride: int | None = None,
    classes: list[str] | None = None,
    default_label: str = "none",
    pad_value: float = 0.0,
    include_none: bool = True,
    include_last: bool = True,
    min_overlap: int = 1,
) -> dict:
    """Fixed-length windows of readings with a single label each.

    Windows slide over every recording. A window gets the label of the gesture whose
    saved camera window overlaps it the most; windows without any overlap get
    `default_label`. stride=None -> window // 2.
    """
    if window <= 0:
        raise ValueError("window must be positive")
    if stride is None:
        stride = max(1, window // 2)
    if stride <= 0:
        raise ValueError("stride must be positive")
    if recordings is None:
        recordings = load_recordings()
    recordings = [r for r in recordings if len(r.times) >= window]
    if not recordings:
        raise ValueError(
            f"No sensor recordings with at least {window} readings in data/sensor"
        )

    all_events = [
        iv.label for r in recordings for iv in _gesture_intervals(r)
    ]
    classes = (
        _default_classes(all_events + [default_label])
        if classes is None
        else list(classes)
    )
    for label in all_events + [default_label]:
        if label not in classes:
            classes.append(label)
    index = {c: i for i, c in enumerate(classes)}

    xs, ys, yidx, sessions, starts, ends, start_indices = [], [], [], [], [], [], []
    for rec in recordings:
        t = len(rec.times)
        ranges = _event_index_ranges(rec)
        starts_i = list(range(0, t - window + 1, stride))
        last_start = t - window
        if include_last and (not starts_i or starts_i[-1] != last_start):
            starts_i.append(last_start)
        for i0 in starts_i:
            i1 = i0 + window
            best_label, best_overlap = default_label, 0
            for e0, e1, label in ranges:
                overlap = min(i1, e1) - max(i0, e0)
                if overlap > best_overlap:
                    best_label, best_overlap = label, overlap
            if best_overlap < min_overlap or (
                not include_none and best_label == default_label
            ):
                continue
            xs.append(rec.values[i0:i1])
            ys.append(best_label)
            yidx.append(index[best_label])
            sessions.append(rec.session)
            starts.append(float(rec.times[i0]))
            ends.append(float(rec.times[i1 - 1]))
            start_indices.append(i0)

    c = recordings[0].values.shape[1]
    if not xs:
        return {
            "X": np.zeros((0, window, c), np.float32),
            "y": np.array([], str),
            "y_idx": np.array([], np.int32),
            "sessions": np.array([], str),
            "start_times": np.array([], np.float64),
            "end_times": np.array([], np.float64),
            "start_indices": np.array([], np.int64),
            "window": window,
            "classes": classes,
        }
    return {
        "X": np.stack(xs).astype(np.float32),
        "y": np.array(ys),
        "y_idx": np.array(yidx, np.int32),
        "sessions": np.array(sessions),
        "start_times": np.array(starts, np.float64),
        "end_times": np.array(ends, np.float64),
        "start_indices": np.array(start_indices, np.int64),
        "window": window,
        "classes": classes,
    }


def extract_window(
    recording: SensorRecording,
    time: float,
    window: int = SENSOR_WINDOW_READINGS,
    position: float = 0.5,
    pad_value: float = 0.0,
) -> np.ndarray:
    """Window of `window` readings around `time` [s] from session start.

    position=0.5 centres the window on `time`; 0.0 starts the window at `time`;
    1.0 ends the window at `time`. Missing readings at the edges are padded.
    Returns (window, C) float32."""
    c = recording.values.shape[1] if recording.values.ndim == 2 else 0
    out = np.full((window, c), pad_value, np.float32)
    if len(recording.times) == 0:
        return out
    k = int(np.searchsorted(recording.times, time))
    k = min(max(k, 0), len(recording.times) - 1)
    i0 = k - round(window * position)
    src0, src1 = max(i0, 0), min(i0 + window, len(recording.times))
    if src1 > src0:
        out[src0 - i0 : src1 - i0] = recording.values[src0:src1]
    return out


def extract_event_window(
    recording: SensorRecording,
    event_index: int,
    window: int = SENSOR_WINDOW_READINGS,
    position: float = 0.5,
    pad_value: float = 0.0,
) -> tuple[np.ndarray, str]:
    """Window centred on the event's camera gesture interval and its label."""
    intervals = _gesture_intervals(recording)
    if not 0 <= event_index < len(intervals):
        raise IndexError(f"event_index {event_index} out of range ({len(intervals)} events)")
    iv = intervals[event_index]
    centre = (iv.start + iv.end) / 2.0
    return (
        extract_window(recording, centre, window, position, pad_value),
        iv.label,
    )


def train_window_model(dataset: dict, classes=None, seed: int = 0, **kw):
    """Train the standard dense GestureModel on flattened windows (convenience helper).

    For other architectures pass `dataset["X"]` directly to your model."""
    from ..core.model import GestureModel

    X = dataset["X"].reshape(len(dataset["X"]), -1)
    return GestureModel.train(
        X, dataset["y"], classes or dataset["classes"], seed=seed, **kw
    )
