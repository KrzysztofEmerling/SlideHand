"""Rozpoznawanie gestów na żywo, osobno dla każdej ręki."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..core.features import sequence_features
from ..core.model import GestureModel


@dataclass
class _HandState:
    buf: deque = field(default_factory=deque)  # surowe landmarki kolejnych klatek
    last_seen: float = -1e9
    streak_label: str | None = None
    streak: int = 0
    last_fired_label: str | None = None
    last_fired_t: float = -1e9
    proba: np.ndarray | None = None


class GestureRecognizer:
    """Bufor landmarków per ręka + klasyfikacja okna + logika wyzwalania.

    Gest jest "wykonany", gdy klasa != brak gestu ma prawdopodobieństwo >= threshold
    przez min_streak kolejnych klatek. Po wyzwoleniu obowiązuje cooldown; ten sam gest
    nie wyzwoli się ponownie, dopóki ręka nie przejdzie przez inny stan.
    """

    def __init__(
        self,
        model: GestureModel,
        none_id: str = "none",
        threshold: float = 0.8,
        min_streak: int = 4,
        cooldown: float = 1.0,
        max_gap: float = 0.3,
    ):
        self.model = model
        self.classes = model.classes
        self.seq_frames = int(
            model.meta["seq_frames"]
        )  # tyle klatek miała próbka przy nagrywaniu
        self.window_frames = model.meta["window_frames"]
        self.none_id = none_id
        self.threshold = threshold
        self.min_streak = min_streak
        self.cooldown = cooldown
        self.max_gap = max_gap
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
        """Dodaje klatkę dla ręki. Zwraca id gestu w chwili jego wyzwolenia, inaczej None."""
        st = self.state[side]
        if t - st.last_seen > self.max_gap:  # ręka zniknęła -> zaczynamy od nowa
            st.buf.clear()
            st.streak = 0
            st.streak_label = None
            st.last_fired_label = None
        st.last_seen = t
        st.buf.append(landmarks)

        # Okno = ostatnie seq_frames klatek (tyle, ile miała nagrana próbka)
        if len(st.buf) < self.seq_frames:
            st.proba = None
            return None

        feat = sequence_features(
            np.stack(st.buf), side, aspect, mirrored, self.window_frames
        )[None]
        proba = self.model.predict_proba(feat)[0]
        st.proba = proba
        k = int(np.argmax(proba))
        label, p = self.classes[k], float(proba[k])

        if label == self.none_id or p < self.threshold:
            st.streak = 0
            st.streak_label = None
            if label == self.none_id and p >= self.threshold:
                st.last_fired_label = (
                    None  # powrót do neutralnej pozycji odblokowuje gest
                )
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
            return label
        return None

    def top(self, side: str, k: int = 3) -> list[tuple[str, float]]:
        p = self.state[side].proba
        if p is None:
            return []
        idx = np.argsort(p)[::-1][:k]
        return [(self.classes[i], float(p[i])) for i in idx]
