"""Live gesture recognition, independently for each hand."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..core.config import load_gestures
from ..core.features import sequence_features
from ..core.model import GestureModel


def _opposite_pairs() -> dict[str, str]:
    gestures, _ = load_gestures()
    return {g.id: g.opposite for g in gestures if g.opposite}


@dataclass
class _HandState:
    buf: deque = field(default_factory=deque)  # raw landmarks from consecutive frames
    last_seen: float = -1e9
    streak_label: str | None = None
    streak: int = 0
    last_fired_label: str | None = None
    last_fired_t: float = -1e9
    last_trigger_label: str | None = None
    last_trigger_t: float = -1e9
    attempt: np.ndarray | None = None


class GestureRecognizer:
    """Per-hand landmark buffer + window classification + triggering logic.

    A gesture is "triggered" when a class other than the no-gesture class
    has a probability >= threshold for min_streak consecutive frames.
    After triggering, a cooldown applies; the same gesture cannot be triggered
    again until the hand transitions to another state. After a gesture in one
    direction, its opposite is ignored for opposite_cooldown seconds.
    """

    def __init__(
        self,
        model: GestureModel,
        none_id: str = "none",
        threshold: float = 0.8,
        min_streak: int = 4,
        cooldown: float = 1.0,
        max_gap: float = 0.3,
        opposite_cooldown: float = 2.0,
        opposites: dict[str, str] | None = None,
    ):
        self.model = model
        self.classes = model.classes
        self.seq_frames = int(
            model.meta["seq_frames"]
        )  # number of frames in a recorded sample
        self.window_frames = model.meta["window_frames"]
        self.none_id = none_id
        self.threshold = threshold
        self.min_streak = min_streak
        self.cooldown = cooldown
        self.max_gap = max_gap
        self.opposite_cooldown = opposite_cooldown
        self.opposites = _opposite_pairs() if opposites is None else dict(opposites)
        self.state: dict[str, _HandState] = {
            s: _HandState(buf=deque(maxlen=self.seq_frames)) for s in ("Right", "Left")
        }

    def update(
        self,
        side: str,
        landmarks: np.ndarray,
        t: float,
        aspect: float,
        mirrored: bool = True,
    ) -> str | None:
        """Add a frame for the hand. Returns the gesture ID when triggered, otherwise None."""
        st = self.state[side]
        if t - st.last_seen > self.max_gap:  # hand disappeared -> start over
            st.buf.clear()
            st.streak = 0
            st.streak_label = None
            st.last_fired_label = None
            st.last_trigger_label = None
        st.last_seen = t
        st.buf.append(landmarks)

        # Window = the last seq_frames frames (same length as a recorded sample)
        if len(st.buf) < self.seq_frames:
            st.attempt = None
            return None

        feat = sequence_features(
            np.stack(st.buf), side, aspect, mirrored, self.window_frames
        )[None]
        proba = self.model.predict_proba(feat)[0]
        st.attempt = proba
        k = int(np.argmax(proba))
        label, p = self.classes[k], float(proba[k])

        if label == self.none_id or p < self.threshold:
            st.streak = 0
            st.streak_label = None
            if label == self.none_id and p >= self.threshold:
                st.last_fired_label = (
                    None  # returning to a neutral position re-enables the gesture
                )
            return None

        opp = self.opposites.get(label)
        if (
            opp is not None
            and st.last_trigger_label == opp
            and t - st.last_trigger_t < self.opposite_cooldown
        ):
            # opposite direction right after a movement - do not count it
            st.streak = 0
            st.streak_label = None
            return None

        st.streak = st.streak + 1 if label == st.streak_label else 1
        st.streak_label = label
        if (
            st.streak >= self.min_streak
            and t - st.last_fired_t >= self.cooldown
            and label != st.last_fired_label
        ):
            st.last_fired_label = label
            st.last_fired_t = t
            st.last_trigger_label = label
            st.last_trigger_t = t
            return label
        return None

    def top(self, side: str, k: int = 3) -> list[tuple[str, float]]:
        p = self.state[side].attempt
        if p is None:
            return []
        idx = np.argsort(p)[::-1][:k]
        return [(self.classes[i], float(p[i])) for i in idx]
