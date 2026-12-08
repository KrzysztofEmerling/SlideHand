"""Save and load recordings (raw landmarks in data/raw).

Data structure:
    data/raw/<session>/meta.json
    data/raw/<session>/samples.npz     (all session trials, overwritten after each recording)
    data/raw/<session>/series_XX.npz   (older format - still loaded)
File contains:
    landmarks (N, Fmax, 21, 3)  float32, padded with NaN
    times     (N, Fmax)         float64, seconds since trial start, padded with NaN
    labels    (N,)              gesture ID
    hands     (N,)              "Right" / "Left"
    aspect    ()                image width/height
    mirrored  ()                whether the camera image was mirrored
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import RAW_DIR


@dataclass
class Sample:
    landmarks: np.ndarray  # (F, 21, 3)
    times: np.ndarray  # (F,)
    label: str
    hand: str
    aspect: float
    mirrored: bool = True
    session: str = ""
    series: int = 0


def save_series(path: Path, samples: list[Sample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not samples:
        path.unlink(missing_ok=True)
        return
    fmax = max(len(s.times) for s in samples)
    n = len(samples)
    lms = np.full((n, fmax, 21, 3), np.nan, dtype=np.float32)
    times = np.full((n, fmax), np.nan, dtype=np.float64)
    for i, s in enumerate(samples):
        lms[i, : len(s.times)] = s.landmarks
        times[i, : len(s.times)] = s.times
    np.savez_compressed(
        path,
        landmarks=lms,
        times=times,
        labels=np.array([s.label for s in samples]),
        hands=np.array([s.hand for s in samples]),
        aspect=np.array(samples[0].aspect),
        mirrored=np.array(samples[0].mirrored),
    )


def load_series(path: Path, session: str = "", series: int = 0) -> list[Sample]:
    d = np.load(path, allow_pickle=False)
    mirrored = bool(d["mirrored"]) if "mirrored" in d.files else True
    out = []
    for i in range(len(d["labels"])):
        valid = ~np.isnan(d["times"][i])
        out.append(
            Sample(
                d["landmarks"][i][valid],
                d["times"][i][valid],
                str(d["labels"][i]),
                str(d["hands"][i]),
                float(d["aspect"]),
                mirrored,
                session,
                series,
            )
        )
    return out


def load_all(raw_dir: Path = RAW_DIR) -> list[Sample]:
    samples = []
    for sess in sorted(p for p in Path(raw_dir).iterdir() if p.is_dir()):
        for f in sorted(sess.glob("*.npz")):
            series = int(f.stem.split("_")[1]) if f.stem.startswith("series_") else 0
            samples += load_series(f, sess.name, series)
    return samples


def write_session_meta(session_dir: Path, meta: dict) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
