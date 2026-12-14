"""Camera with an optional software FPS limit."""

from __future__ import annotations

import time

import cv2


class FpsLimitedCamera:
    """Camera with a software FPS limit. Excess frames are grabbed and discarded,
    so the returned frame is always fresh (without delay from the camera buffer).
    The actual FPS will not exceed the limit, but may be lower if processing cannot keep up."""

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
            if now >= self._next - 0.004:  # tolerance for intervals between camera frames
                break
        # uniform schedule; after a long delay, do not attempt to "catch up" with consecutive frames
        self._next = max(self._next + self.interval, now + 0.5 * self.interval)
        return self.cap.retrieve()

    def release(self):
        self.cap.release()

    def __getattr__(self, name):
        return getattr(self.cap, name)


def open_camera(
    index: int = 0, width: int = 1280, height: int = 720, fps: float | None = None
):
    """fps - frames per second limit (None = unlimited, as fast as the camera allows)."""
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {index}")
    if fps:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return FpsLimitedCamera(cap, fps)
    return cap
