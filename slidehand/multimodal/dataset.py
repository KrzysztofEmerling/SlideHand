"""Dataset loading, temporal alignment, augmentation, and persistence for paired ESP32-S3 + video data.

Reads sessions recorded by `5_session_recording.ipynb`:
    data/sensor/<session>/samples.npz
    data/sensor/<session>/meta.json    (hand, mirrored, margin, optional aspect)

Produces paired tensors consumed identically by both Variant A and Variant B:
    X_sensor: (N, T_sensor, C) float32  - resampled ESP32-S3 readings
    X_video:  (N, T_video, 65) float32  - resampled hand shape (63) + palm trajectory (2) per frame
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..core.config import PROCESSED_DIR, SENSOR_DIR, SENSOR_WINDOW_STEPS, WINDOW_FRAMES
from ..core.features import sequence_frame_features
from ..sensor.dataset import SensorSample, load_samples

DEFAULT_ASPECT = 16.0 / 9.0
DEFAULT_HAND = "Right"


@dataclass
class MultimodalRecord:
    """Single paired ESP32-S3 + camera sample with session metadata."""

    values: np.ndarray  # (T, C) ESP32-S3 readings
    times: np.ndarray  # (T,) seconds from start of camera window
    landmarks: np.ndarray  # (F, 21, 3) MediaPipe landmarks
    label: str
    proba: float
    duration: float
    session: str = ""
    hand: str = DEFAULT_HAND
    aspect: float = DEFAULT_ASPECT
    mirrored: bool = True
    margin: float = 0.0

    @classmethod
    def from_sensor_sample(cls, s: SensorSample, meta: dict | None = None) -> MultimodalRecord:
        meta = meta or {}
        return cls(
            values=s.values,
            times=s.times,
            landmarks=s.landmarks,
            label=s.label,
            proba=s.proba,
            duration=s.duration,
            session=s.session,
            hand=str(meta.get("hand", DEFAULT_HAND)),
            aspect=float(meta.get("aspect", DEFAULT_ASPECT)),
            mirrored=bool(meta.get("mirrored", True)),
            margin=float(meta.get("margin", 0.0)),
        )


def _load_session_meta(session_dir: Path) -> dict:
    meta_path = session_dir / "meta.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def load_multimodal_records(
    sensor_dir: Path = SENSOR_DIR,
    gesture_ids: list[str] | tuple[str, ...] | None = None,
    hands: tuple[str, ...] | None = None,
    min_sensor_readings: int = 2,
    verbose: bool = True,
) -> list[MultimodalRecord]:
    """Load all paired ESP+video records from `data/sensor/<session>/`."""
    sensor_dir = Path(sensor_dir)
    if not sensor_dir.exists():
        return []

    allowed = set(gesture_ids) if gesture_ids is not None else None
    records: list[MultimodalRecord] = []
    skipped_short = 0

    for sess in sorted(p for p in sensor_dir.iterdir() if p.is_dir()):
        samples_path = sess / "samples.npz"
        if not samples_path.exists():
            continue
        meta = _load_session_meta(sess)
        for s in load_samples(samples_path, sess.name):
            if allowed is not None and s.label not in allowed:
                continue
            if hands and str(meta.get("hand", DEFAULT_HAND)) not in hands:
                continue
            if len(s.times) < min_sensor_readings or s.values.ndim != 2 or s.values.shape[1] == 0:
                skipped_short += 1
                continue
            if len(s.landmarks) < 2:
                skipped_short += 1
                continue
            records.append(MultimodalRecord.from_sensor_sample(s, meta))

    if verbose and skipped_short:
        print(f"Skipped {skipped_short} incomplete/empty sensor records.")
    return records


def data_status(
    sensor_dir: Path = SENSOR_DIR,
    gesture_ids: list[str] | tuple[str, ...] | None = None,
    min_samples_per_class: int = 10,
) -> dict:
    """Inspect completeness of paired ESP+video recordings without raising."""
    records = load_multimodal_records(sensor_dir, gesture_ids=gesture_ids, verbose=False)
    cnt = Counter(r.label for r in records)
    sessions = sorted({r.session for r in records})
    channels = sorted({int(r.values.shape[1]) for r in records})
    issues: list[str] = []

    if not records:
        issues.append(
            f"No paired ESP+video samples found in {sensor_dir}. Record sessions with 5_session_recording.ipynb."
        )
    else:
        if len(channels) > 1:
            issues.append(f"Inconsistent sensor channel counts across sessions: {channels}")
        expected = list(gesture_ids) if gesture_ids is not None else sorted(cnt)
        if len(expected) < 2:
            issues.append("At least 2 gesture classes are required for training.")
        missing = [g for g in expected if cnt[g] == 0]
        if missing:
            issues.append(f"Missing classes (0 samples): {missing}")
        low = {g: cnt[g] for g in expected if 0 < cnt[g] < min_samples_per_class}
        if low:
            issues.append(f"Few samples (< {min_samples_per_class}): {low}")
        if len(sessions) < 3:
            issues.append(
                f"Only {len(sessions)} session(s) available; >= 3 recommended for session-based GroupKFold CV."
            )

    ready = bool(records) and len(channels) == 1 and len(cnt) >= 2 and all(
        cnt[g] > 0 for g in (gesture_ids if gesture_ids is not None else cnt)
    )
    return {
        "ready": ready,
        "n_samples": len(records),
        "n_sessions": len(sessions),
        "sessions": sessions,
        "channels": channels[0] if len(channels) == 1 else channels,
        "class_counts": dict(cnt),
        "issues": issues,
    }


def _dedupe_time_series(times: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort by timestamp and average readings sharing identical timestamps."""
    t = np.asarray(times, dtype=np.float64)
    v = np.asarray(values, dtype=np.float32)
    order = np.argsort(t, kind="mergesort")
    t, v = t[order], v[order]
    uniq_t, inv = np.unique(t, return_inverse=True)
    if len(uniq_t) == len(t):
        return t, v
    counts = np.bincount(inv).astype(np.float32)[:, None]
    summed = np.zeros((len(uniq_t), v.shape[1]), dtype=np.float32)
    np.add.at(summed, inv, np.nan_to_num(v, nan=0.0))
    return uniq_t, summed / np.maximum(counts, 1.0)


def resample_sensor_window(
    values: np.ndarray,
    times: np.ndarray,
    duration: float,
    n_steps: int = SENSOR_WINDOW_STEPS,
    include_margin: bool = False,
    margin: float = 0.0,
) -> np.ndarray:
    """Linearly interpolate a variable-length ESP stream (T, C) onto `n_steps` uniform steps.

    If `include_margin` is False (default), aligns onto [0, duration] to match the camera window.
    If `include_margin` is True, aligns onto [-margin, duration + margin] (or observed range if margin <= 0).
    """
    t, v = _dedupe_time_series(times, values)
    c = v.shape[1]
    out = np.zeros((n_steps, c), dtype=np.float32)
    if len(t) == 0:
        return out
    if len(t) == 1 or t[-1] <= t[0]:
        out[:] = np.nan_to_num(v[0], nan=0.0)
        return out

    if include_margin:
        if margin > 0:
            t0, t1 = -margin, max(duration, 1e-3) + margin
        else:
            t0, t1 = float(t[0]), float(t[-1])
    else:
        t0 = 0.0
        t1 = duration if duration > 1e-3 else float(t[-1])
        if t1 <= t0:
            t0, t1 = float(t[0]), float(t[-1])

    grid = np.linspace(t0, t1, n_steps, dtype=np.float64)
    for j in range(c):
        col = v[:, j]
        valid = np.isfinite(col)
        if not valid.any():
            out[:, j] = 0.0
        elif valid.sum() == 1:
            out[:, j] = col[valid][0]
        else:
            out[:, j] = np.interp(grid, t[valid], col[valid])
    return out


def augment_sensor_window(
    x: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.03,
    scale_range: tuple[float, float] = (0.85, 1.15),
    shift_frac: float = 0.05,
) -> np.ndarray:
    """Mild augmentation for sensor windows: amplitude scaling, time shift, and Gaussian noise."""
    w = x.astype(np.float32, copy=True)
    n, c = w.shape
    scale = rng.uniform(scale_range[0], scale_range[1], size=(1, c)).astype(np.float32)
    w *= scale

    max_shift = int(round(n * shift_frac))
    if max_shift > 0:
        shift = int(rng.integers(-max_shift, max_shift + 1))
        if shift > 0:
            w[shift:] = w[:-shift]
            w[:shift] = w[0:1]
        elif shift < 0:
            w[:shift] = w[-shift:]
            w[shift:] = w[-1:]

    if noise_std > 0:
        ch_std = np.maximum(w.std(axis=0, keepdims=True), 1e-3)
        w += rng.normal(0.0, noise_std, size=w.shape).astype(np.float32) * ch_std
    return w


@dataclass
class MultimodalAugConfig:
    """Synchronized augmentation configuration applied ONLY to training rows."""

    aug_copies: int = 4  # number of augmented copies per original sample (0 = disabled)
    sensor_noise_std: float = 0.03
    sensor_scale_range: tuple[float, float] = (0.85, 1.15)
    sensor_shift_frac: float = 0.05


def build_multimodal_dataset(
    records: list[MultimodalRecord],
    n_sensor_steps: int = SENSOR_WINDOW_STEPS,
    n_video_frames: int = WINDOW_FRAMES,
    include_margin: bool = False,
    aug: MultimodalAugConfig = MultimodalAugConfig(),
    seed: int = 0,
    min_proba: float | None = None,
) -> dict:
    """Convert raw `MultimodalRecord` list into aligned `(X_sensor, X_video, y)` tensors.

    Every row tracks `source` (index of the original record) and `augmented` so that
    cross-validation can strictly isolate augmented copies to the training fold only.
    Samples with teacher confidence `proba < min_proba` are flagged in `low_conf`
    and skipped only during training (remaining in validation/test for fair comparison).
    """
    if not records:
        raise ValueError(
            "Cannot build multimodal dataset: 0 records provided. "
            "Record paired ESP+video sessions with 5_session_recording.ipynb first."
        )
    ch_counts = {int(r.values.shape[1]) for r in records}
    if len(ch_counts) != 1:
        by_sess: dict[str, set[int]] = {}
        for r in records:
            by_sess.setdefault(r.session, set()).add(int(r.values.shape[1]))
        raise ValueError(f"Inconsistent sensor channel counts across sessions: {by_sess}")

    rng = np.random.default_rng(seed)
    X_sensor, X_video, src, augmented = [], [], [], []

    for i, r in enumerate(records):
        s_base = resample_sensor_window(
            r.values,
            r.times,
            r.duration,
            n_steps=n_sensor_steps,
            include_margin=include_margin,
            margin=r.margin,
        )
        v_base = sequence_frame_features(
            r.landmarks,
            r.hand,
            r.aspect,
            r.mirrored,
            n=n_video_frames,
            rng=None,
        )
        X_sensor.append(s_base)
        X_video.append(v_base)
        src.append(i)
        augmented.append(False)

        for _ in range(aug.aug_copies):
            s_aug = augment_sensor_window(
                s_base,
                rng,
                noise_std=aug.sensor_noise_std,
                scale_range=aug.sensor_scale_range,
                shift_frac=aug.sensor_shift_frac,
            )
            v_aug = sequence_frame_features(
                r.landmarks,
                r.hand,
                r.aspect,
                r.mirrored,
                n=n_video_frames,
                rng=rng,
            )
            X_sensor.append(s_aug)
            X_video.append(v_aug)
            src.append(i)
            augmented.append(True)

    src_arr = np.array(src, dtype=np.int64)
    labels = np.array([r.label for r in records])[src_arr]
    probas = np.array([r.proba for r in records], dtype=np.float32)[src_arr]
    sessions = np.array([r.session for r in records])[src_arr]
    low_conf = (
        probas < float(min_proba)
        if min_proba is not None
        else np.zeros(len(src_arr), dtype=bool)
    )

    return {
        "X_sensor": np.stack(X_sensor).astype(np.float32),
        "X_video": np.stack(X_video).astype(np.float32),
        "y": labels,
        "proba": probas,
        "source": src_arr,
        "augmented": np.array(augmented, dtype=bool),
        "low_conf": low_conf,
        "session": sessions,
        "config": {
            "n_sensor_steps": int(n_sensor_steps),
            "n_video_frames": int(n_video_frames),
            "n_sensor_channels": int(next(iter(ch_counts))),
            "n_video_features": int(X_video[0].shape[1]),
            "include_margin": bool(include_margin),
            "min_proba": min_proba,
            "aug": asdict(aug),
        },
    }


def rows(ds: dict, idx, train: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select `(X_sensor, X_video, y)` rows for original record indices `idx`.

    train=True  -> includes augmented copies, excludes low-confidence pseudo-labels
    train=False -> includes ONLY original samples (including low-confidence)
    """
    m = np.isin(ds["source"], idx) & (~ds["low_conf"] if train else ~ds["augmented"])
    return ds["X_sensor"][m], ds["X_video"][m], ds["y"][m]


def save_multimodal_dataset(ds: dict, name: str) -> Path:
    """Save aligned dataset to `data/processed/<name>.npz`."""
    path = PROCESSED_DIR / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        **{k: v for k, v in ds.items() if k != "config"},
        config=json.dumps(ds["config"]),
    )
    return path


def load_multimodal_dataset(name: str) -> dict:
    """Load aligned dataset from `data/processed/<name>.npz`."""
    path = PROCESSED_DIR / f"{name}.npz"
    d = np.load(path, allow_pickle=False)
    return {
        "low_conf": np.zeros(len(d["y"]), dtype=bool),
        **{k: d[k] for k in d.files if k != "config"},
        "config": json.loads(str(d["config"])),
    }


def describe(ds: dict) -> str:
    n_orig = int((~ds["augmented"]).sum())
    n_total = len(ds["y"])
    s_shape = ds["X_sensor"].shape[1:]
    v_shape = ds["X_video"].shape[1:]
    text = (
        f"{n_orig} samples -> {n_total} rows (x{n_total / max(n_orig, 1):.1f}) | "
        f"sensor: {s_shape}, video: {v_shape}"
    )
    skipped = int((ds["low_conf"] & ~ds["augmented"]).sum())
    if skipped:
        text += f" | low-confidence skipped in training: {skipped}"
    return text


def make_synthetic_records(
    classes: tuple[str, ...] = ("none", "swipe_left", "swipe_right"),
    n_sessions: int = 4,
    samples_per_class_per_session: int = 12,
    sensor_channels: int = 6,
    sensor_hz: float = 100.0,
    video_frames: int = 12,
    duration: float = 1.0,
    margin: float = 0.2,
    noise_level: float = 0.45,
    seed: int = 42,
) -> list[MultimodalRecord]:
    """Generate synthetic paired ESP+video records ONLY for pipeline smoke-testing.

    Do NOT use this for real model selection — replace with recorded sessions from
    `5_session_recording.ipynb` once data collection is complete.
    """
    rng = np.random.default_rng(seed)
    records: list[MultimodalRecord] = []

    for s_idx in range(n_sessions):
        session_name = f"synthetic_s{s_idx + 1}"
        # Small session-level bias to simulate different users/mounting angles
        sess_bias = rng.normal(0.0, 0.2, size=(1, sensor_channels)).astype(np.float32)

        for c_idx, label in enumerate(classes):
            for _ in range(samples_per_class_per_session):
                t_start = -margin
                t_end = duration + margin
                n_t = max(10, int(round((t_end - t_start) * sensor_hz)))
                t = np.linspace(t_start, t_end, n_t, dtype=np.float64)
                phase = np.clip(t / max(duration, 1e-3), 0.0, 1.0)

                vals = rng.normal(0.0, noise_level, size=(n_t, sensor_channels)).astype(
                    np.float32
                ) + sess_bias
                # Class-dependent temporal pulse in ESP channels
                if label == "swipe_left":
                    pulse = -np.sin(np.pi * phase).astype(np.float32)
                    vals[:, 0] += 1.4 * pulse
                    if sensor_channels > 1:
                        vals[:, 1] += 0.7 * np.cos(np.pi * phase).astype(np.float32)
                elif label == "swipe_right":
                    pulse = np.sin(np.pi * phase).astype(np.float32)
                    vals[:, 0] += 1.4 * pulse
                    if sensor_channels > 1:
                        vals[:, 1] -= 0.7 * np.cos(np.pi * phase).astype(np.float32)
                elif c_idx > 2:
                    pulse = np.sin((c_idx - 1) * np.pi * phase).astype(np.float32)
                    vals[:, c_idx % sensor_channels] += 1.2 * pulse

                # Synthetic MediaPipe-like hand landmarks (F, 21, 3)
                base_hand = np.zeros((21, 3), dtype=np.float32)
                base_hand[9, 1] = -0.15  # wrist -> middle MCP gives nonzero hand size
                for j in range(1, 21):
                    base_hand[j] += np.array(
                        [(j % 5 - 2) * 0.02, -((j - 1) // 5 + 1) * 0.03, 0.0],
                        dtype=np.float32,
                    )
                lms = np.repeat(base_hand[None, :, :], video_frames, axis=0)
                vp = np.linspace(0.0, 1.0, video_frames, dtype=np.float32)[:, None]
                if label == "swipe_left":
                    lms[:, :, 0] -= 0.25 * vp
                elif label == "swipe_right":
                    lms[:, :, 0] += 0.25 * vp
                elif c_idx > 2:
                    lms[:, :, 1] += 0.2 * np.sin(np.pi * vp)
                lms += rng.normal(0.0, 0.015 * (1.0 + noise_level), size=lms.shape).astype(
                    np.float32
                )

                proba = float(np.clip(rng.normal(0.93, 0.05), 0.55, 0.99))
                records.append(
                    MultimodalRecord(
                        values=vals,
                        times=t,
                        landmarks=lms,
                        label=label,
                        proba=proba,
                        duration=duration,
                        session=session_name,
                        hand=DEFAULT_HAND,
                        aspect=DEFAULT_ASPECT,
                        mirrored=True,
                        margin=margin,
                    )
                )
    return records
