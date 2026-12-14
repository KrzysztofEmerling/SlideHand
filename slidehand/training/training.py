"""Dataset preparation with augmentation, saving to data/processed, cross-validation, and training."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from ..core.config import PROCESSED_DIR
from ..core.dataset import Sample, load_all
from ..core.features import sequence_features
from ..core.model import GestureModel
from .augment import rotate_sample, rotation_angles
from .outliers import find_outliers


def load_training_samples(
    gesture_ids, seq_frames: int | None = None, hands=None, verbose=True
):
    """Load gesture samples from the configuration with a uniform sequence length
    (the most common length by default).
    hands - e.g. ("Right",) to include only the right hand.
    Returns (samples, seq_frames)."""
    samples = [
        s
        for s in load_all()
        if s.label in gesture_ids and (not hands or s.hand in hands)
    ]
    assert samples, "No data - run 1_data_collection.ipynb first"
    lengths = Counter(len(s.landmarks) for s in samples)
    seq_frames = seq_frames or lengths.most_common(1)[0][0]
    samples = [s for s in samples if len(s.landmarks) == seq_frames]
    if verbose:
        if len(lengths) > 1:
            print(
                f"Skipped samples with a length other than {seq_frames} frames:",
                {n: c for n, c in lengths.items() if n != seq_frames},
            )
        print(
            f"Samples: {len(samples)}, sessions: {len({s.session for s in samples})}, "
            f"length: {seq_frames} frames, recording FPS: {recording_fps(samples):.1f}"
        )
        cnt = Counter(s.label for s in samples)
        for g in gesture_ids:
            print(f"  {g:14s} {cnt[g]:4d}")
    return samples, seq_frames


def recording_fps(samples: list[Sample]) -> float:
    """Median actual recording FPS (calculated from frame timestamps)."""
    return float(
        np.median(
            [
                (len(s.times) - 1) / (s.times[-1] - s.times[0])
                for s in samples
                if s.times[-1] > s.times[0]
            ]
        )
    )


@dataclass
class AugConfig:
    rot_mode: str | None = (
        None  # None | "random" | "grid" - 3D rotations (slidehand/augment.py)
    )
    rot_max_deg: float = 3.0
    rot_axes: tuple = ("x", "y")
    rot_copies: int = 4  # only for "random"
    aug2d_copies: int = (
        0  # copies with 2D augmentation (in-plane rotation, scaling, noise)
    )


def build_dataset(
    samples: list[Sample],
    aug: AugConfig = AugConfig(),
    seed: int = 0,
    min_swipe: float | None = None,
) -> dict:
    """Extract features from samples and their augmented copies. Each row tracks
    the original sample it came from (`source`), allowing validation to use only
    copies of training samples for training.
    min_swipe - swipe samples with weaker movement (outliers.py) are marked as `outlier`
    and skipped during training; they remain in the test set so that results with and
    without the filter are comparable."""
    rng = np.random.default_rng(seed)
    X, src, augmented = [], [], []
    for i, s in enumerate(samples):
        variants = [s]
        if aug.rot_mode:
            variants += [
                rotate_sample(s, a)
                for a in rotation_angles(
                    aug.rot_mode, aug.rot_max_deg, aug.rot_axes, aug.rot_copies, rng
                )
            ]
        for j, v in enumerate(variants):
            for k in range(1 + aug.aug2d_copies):
                X.append(
                    sequence_features(
                        v.landmarks,
                        v.hand,
                        v.aspect,
                        v.mirrored,
                        rng=rng if k else None,
                    )
                )
                src.append(i)
                augmented.append(j > 0 or k > 0)
    src = np.array(src)
    return {
        "X": np.stack(X),
        "y": np.array([s.label for s in samples])[src],
        "source": src,
        "augmented": np.array(augmented),
        "outlier": find_outliers(samples, min_swipe)[src],
        "session": np.array([s.session for s in samples])[src],
        "aug": asdict(aug),
    }


def save_dataset(ds: dict, name: str):
    """Save the dataset to data/processed/<name>.npz."""
    path = PROCESSED_DIR / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, **{k: v for k, v in ds.items() if k != "aug"}, aug=json.dumps(ds["aug"])
    )
    return path


def load_dataset(name: str) -> dict:
    d = np.load(PROCESSED_DIR / f"{name}.npz")
    return {
        "outlier": np.zeros(len(d["y"]), bool),  # missing in older files
        **{k: d[k] for k in d.files if k != "aug"},
        "aug": json.loads(str(d["aug"])),
    }


def describe(ds: dict) -> str:
    n = int((~ds["augmented"]).sum())
    text = f"{n} samples -> {len(ds['y'])} feature vectors (x{len(ds['y']) / n:.0f}), feature dimension {ds['X'].shape[1]}"
    skipped = outlier_counts(ds)
    return text + (f"\nSkipped during training: {skipped}" if skipped else "")


def outlier_counts(ds: dict) -> dict:
    """Number of samples skipped during training in each session."""
    m = ds["outlier"] & ~ds["augmented"]
    return dict(sorted(Counter(ds["session"][m].tolist()).items()))


def cv_splits(samples: list[Sample], n_splits: int = 5, seed: int = 0):
    """With >= 3 sessions, split by session (GroupKFold); otherwise use stratified random splits.
    Indices refer to the sample list (not dataset rows). Returns (splits, description)."""
    labels = np.array([s.label for s in samples])
    groups = np.array([s.session for s in samples])
    n_sessions = len(set(groups))
    if n_sessions >= 3:
        cv = GroupKFold(min(n_splits, n_sessions))
        return list(
            cv.split(samples, labels, groups)
        ), f"by session ({cv.n_splits} folds, test = unseen session)"
    n = max(2, min(n_splits, Counter(labels).most_common()[-1][1]))
    cv = StratifiedKFold(n, shuffle=True, random_state=seed)
    return list(
        cv.split(samples, labels)
    ), f"random, {n} folds (fewer than 3 sessions - optimistic result)"


def rows(ds: dict, idx, train: bool):
    """Dataset rows for samples `idx`: for training, include copies and exclude outliers;
    for testing, use only the original samples (including outliers)."""
    m = np.isin(ds["source"], idx) & (~ds["outlier"] if train else ~ds["augmented"])
    return ds["X"][m], ds["y"][m]


def train(ds: dict, idx=None, classes=None, seed: int = 0, **kw) -> GestureModel:
    """Train a model on samples `idx` (None = all samples) including their copies, excluding outliers."""
    X, y = rows(ds, ds["source"] if idx is None else idx, train=True)
    return GestureModel.train(X, y, classes, seed=seed, **kw)


def rotate_test(samples, max_deg, axes=("x", "y"), seed=0):
    """Rotate samples by random angles in [-max_deg, max_deg] on each axis (robustness test)."""
    rng = np.random.default_rng(seed)
    return [
        rotate_sample(
            s, dict(zip(axes, map(float, rng.uniform(-max_deg, max_deg, len(axes)))))
        )
        for s in samples
    ]


@dataclass
class CVResult:
    fold_acc: list = field(default_factory=list)
    fold_f1: list = field(default_factory=list)
    y_true: list = field(default_factory=list)
    y_pred: list = field(default_factory=list)
    index: list = field(default_factory=list)  # trial index for y_true / y_pred
    train_sec: float = 0.0
    rotated_acc: dict = field(default_factory=dict)  # angle -> accuracy per fold

    @property
    def acc(self):
        return float(np.mean(self.fold_acc))


def cross_validate(
    ds: dict,
    splits,
    classes,
    seed: int = 0,
    samples=None,
    test_angles=(),
    verbose=False,
) -> CVResult:
    """Cross-validation; augmented copies are used only for training.
    test_angles (requires samples) - additional evaluation on test samples rotated by each angle."""
    res = CVResult(rotated_acc={a: [] for a in test_angles})
    for k, (tr, te) in enumerate(splits):
        t0 = time.perf_counter()
        model = train(ds, tr, classes, seed=seed + k)
        res.train_sec += time.perf_counter() - t0
        Xte, yte = rows(ds, te, train=False)
        pred = model.predict(Xte)
        res.fold_acc.append(accuracy_score(yte, pred))
        res.fold_f1.append(f1_score(yte, pred, average="macro"))
        res.y_true += list(yte)
        res.y_pred += list(pred)
        res.index += np.sort(te).tolist()  # row order from rows()
        for a in test_angles:
            rot = rotate_test([samples[i] for i in te], a, seed=1000 + k)
            Xr = np.stack(
                [
                    sequence_features(s.landmarks, s.hand, s.aspect, s.mirrored)
                    for s in rot
                ]
            )
            res.rotated_acc[a].append(
                accuracy_score([s.label for s in rot], model.predict(Xr))
            )
        if verbose:
            print(f"  fold {k + 1}/{len(splits)}: accuracy {res.fold_acc[-1]:.3f}")
    return res
