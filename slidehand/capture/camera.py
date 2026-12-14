"""Kamera z opcjonalnym programowym limitem FPS."""

from __future__ import annotations

import time

import cv2


class FpsLimitedCamera:
    """Kamera z programowym limitem FPS. Klatki nadmiarowe są pobierane (grab) i odrzucane,
    więc zwracana klatka jest zawsze świeża (bez opóźnienia z bufora kamery).
    Rzeczywisty FPS nie przekroczy limitu, ale może być niższy, jeśli przetwarzanie nie nadąża."""

    def __init__(self, cap: cv2.VideoCapture, fps: float):
        self.cap, self.interval = cap, 1.0 / fps
        self._next = None

    def read(self):
        if self._next is None:
            self._next = time.monotonic()
        while True:
            if not self.cap.grab():
                return False, None
            now = time.monotonic()
            if now >= self._next - 0.004:  # tolerancja na odstęp między klatkami kamery
                break
        # równomierny harmonogram; po dużym opóźnieniu nie "nadrabiamy" seryjnie
        self._next = max(self._next + self.interval, now + 0.5 * self.interval)
        return self.cap.retrieve()

    def release(self):
        self.cap.release()

    def __getattr__(self, name):
        return getattr(self.cap, name)


def open_camera(
    index: int = 0, width: int = 1280, height: int = 720, fps: float | None = None
):
    """fps - limit klatek na sekundę (None = bez limitu, tyle ile daje kamera)."""
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise RuntimeError(f"Nie można otworzyć kamery {index}")
    if fps:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return FpsLimitedCamera(cap, fps)
    return cap
