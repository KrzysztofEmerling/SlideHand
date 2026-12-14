"""Recording quality inspection and comparison of people (session groups). Writes nothing to data/ or models/."""

from __future__ import annotations

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from ..core.dataset import Sample
from ..core.features import PALM, to_aspect
from .outliers import DIRECTION, MIN_SWIPE, swipe_motion
from .training import AugConfig, build_dataset, rows, train

# Thresholds for a "suspicious" trial (distances in hand sizes)
FINGERS = [[0, *range(i, i + 4)] for i in (1, 5, 9, 13, 17)]  # for drawing the hand
MAX_NONE = 3.0  # such a large displacement in "no gesture" looks like a gesture
MAX_RETURN = 0.3  # part of the movement reversed before the end of the trial
MAX_GAP = 0.25  # s gap between frames (lost hand)


def trajectory(s: Sample) -> np.ndarray:
    """Horizontal movement of the palm center relative to the first frame, in hand sizes."""
    w = to_aspect(s.landmarks, s.aspect, s.mirrored)
    size = np.linalg.norm(w[:, 9, :2] - w[:, 0, :2], axis=1).mean()
    x = w[:, PALM, 0].mean(axis=1)
    return (x - x[0]) / max(float(size), 1e-4)


def sample_metrics(s: Sample) -> dict:
    """Metrics of a single trial."""
    w = to_aspect(s.landmarks, s.aspect, s.mirrored)
    v = w[:, 9, :2] - w[:, 0, :2]
    a, b = w[:, 5, :2] - w[:, 0, :2], w[:, 17, :2] - w[:, 0, :2]
    t = trajectory(s)
    dt = np.diff(s.times)
    xy = s.landmarks[..., :2]
    return {
        "displacement": float(t[-1]),
        "movement range": float(np.ptp(t)),
        "hand size": float(np.linalg.norm(v, axis=1).mean()),
        "hand angle [°]": float(np.degrees(np.arctan2(v[0, 0], -v[0, 1]))),
        "hand side": float(
            np.mean(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] > 0)
        ),  # fraction of frames with the palm facing one side of the camera
        "FPS": float(1 / np.median(dt)),
        "max gap [s]": float(dt.max()),
        "out of frame": float(((xy < 0) | (xy > 1)).any(axis=(1, 2)).mean()),
    }


def problems(s: Sample, min_swipe: float = MIN_SWIPE) -> list[str]:
    """Reasons to inspect a trial (an empty list = no concerns)."""
    m, out = sample_metrics(s), []
    move, rng = m["displacement"], m["movement range"]
    if s.label in DIRECTION:
        if swipe_motion(s) < min_swipe:
            out.append("no swipe")
        elif rng > 0 and (rng - abs(move)) / rng > MAX_RETURN:
            out.append("hand returned")
    elif abs(move) > MAX_NONE:
        out.append("no gesture looks like a gesture")
    if m["max gap [s]"] > MAX_GAP:
        out.append("lost frames")
    if m["out of frame"] > 0:
        out.append("out of frame")
    return out


def group_of(session: str, groups: dict) -> str | None:
    """Group name based on the beginning of the session name."""
    return next((g for g, prefix in groups.items() if session.startswith(prefix)), None)


def print_metrics(samples, labels):
    """Metric medians for each gesture and session."""
    names = list(sample_metrics(samples[0]))
    print(f"{'':44s}" + "".join(f"{n:>17s}" for n in names))
    for label in labels:
        for ses in sorted({s.session for s in samples}):
            part = [s for s in samples if s.session == ses and s.label == label]
            if part:
                m = [list(sample_metrics(s).values()) for s in part]
                med = "".join(f"{v:17.2f}" for v in np.median(m, axis=0))
                print(f"{label:12s} {ses:31s}" + med)


def print_problems(samples, min_swipe: float = MIN_SWIPE):
    """Number of suspicious trials in each session."""
    for ses in sorted({s.session for s in samples}):
        part = [problems(s, min_swipe) for s in samples if s.session == ses]
        cnt = Counter(p for ps in part for p in ps)
        n = sum(bool(p) for p in part)
        print(f"{ses:31s} {n:3d}/{len(part)}  {dict(cnt.most_common())}")


def session_index(samples) -> list[int]:
    """Index of each trial within its session (from 0)."""
    seen = Counter()
    out = []
    for s in samples:
        out.append(seen[s.session])
        seen[s.session] += 1
    return out


def plot_outliers(samples, min_swipe: float = MIN_SWIPE, cols: int = 6):
    """Preview of swipe trials below the threshold, weakest first: the hand from the first
    frame (light) to the last (dark), in mirror view."""
    items = [(swipe_motion(s), k, s) for k, s in zip(session_index(samples), samples)]
    items = sorted((x for x in items if x[0] < min_swipe), key=lambda x: x[0])
    if not items:
        print("No trials below the threshold")
        return
    n_rows = -(-len(items) // cols)
    fig, axes = plt.subplots(
        n_rows, cols, figsize=(2.6 * cols, 2.8 * n_rows), squeeze=False
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, (motion, k, s) in zip(axes.flat, items):
        w = to_aspect(s.landmarks, s.aspect, s.mirrored)
        for f, hand in enumerate(w):
            color = plt.cm.Blues(0.2 + 0.8 * f / (len(w) - 1))
            for finger in FINGERS:
                ax.plot(*hand[finger, :2].T, color=color, linewidth=1)
        ax.set_aspect("equal", adjustable="datalim")
        ax.invert_yaxis()
        ax.set_title(f"{s.session}\n#{k} {s.label}: {motion:.2f}", fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_trajectories(samples, labels, groups):
    """Horizontal movement: row = gesture, column = group, color = session."""
    fig, axes = plt.subplots(
        len(labels),
        len(groups),
        figsize=(6 * len(groups), 2.8 * len(labels)),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    for j, g in enumerate(groups):
        part = [s for s in samples if group_of(s.session, groups) == g]
        colors = {x: f"C{i}" for i, x in enumerate(sorted({s.session for s in part}))}
        for i, label in enumerate(labels):
            ax = axes[i, j]
            for ses, c in colors.items():
                T = [trajectory(s) for s in part if (s.session, s.label) == (ses, label)]
                if T:
                    ax.plot(np.transpose(T), color=c, alpha=0.15, linewidth=0.8)
                    ax.plot(np.median(T, axis=0), color=c, linewidth=2.5, label=ses)
            ax.set_title(f"{g}: {label}", loc="left")
            ax.legend(frameon=False, fontsize=7)
        axes[-1, j].set_xlabel("frame")
    fig.supylabel("horizontal movement [hand sizes]")
    plt.tight_layout()
    plt.show()


def feature_sets(samples, aug: AugConfig | None = None) -> dict:
    """The same dataset in three versions: all features, hand shape only, movement only."""
    ds = build_dataset(samples, aug or AugConfig(aug2d_copies=5))
    n_traj = ds["X"].shape[1] // 65 * 2  # per frame: 63 shape features + 2 movement features
    return {
        "all": ds,
        "shape": {**ds, "X": ds["X"][:, :-n_traj]},
        "movement": {**ds, "X": ds["X"][:, -n_traj:]},
    }


def transfer_splits(samples, groups) -> dict:
    """Splits {description: (train, test)}: a new session of the same person and a new person."""
    ses = np.array([s.session for s in samples])
    grp = np.array([group_of(s, groups) for s in ses])
    out = {}
    for g in groups:
        for s in sorted(set(ses[grp == g])):
            out[f"{g} -> {s}"] = (
                np.flatnonzero((grp == g) & (ses != s)),
                np.flatnonzero(ses == s),
            )
    for g in groups:
        for h in groups:
            if g != h:
                out[f"{g} -> {h} (other person)"] = (
                    np.flatnonzero(grp == g),
                    np.flatnonzero(grp == h),
                )
    return out


def evaluate(ds, split, classes, seeds=(0, 1, 2)):
    """Mean accuracy over `seeds` and the error counts of each test trial {index: Counter}."""
    tr, te = split
    acc, errors = [], {}
    X, y = rows(ds, te, train=False)
    for seed in seeds:
        pred = train(ds, tr, classes, seed=seed).predict(X)
        acc.append(float((pred == y).mean()))
        for i, p, t in zip(te, pred, y):
            if p != t:
                errors.setdefault(int(i), Counter())[str(p)] += 1
    return float(np.mean(acc)), errors
