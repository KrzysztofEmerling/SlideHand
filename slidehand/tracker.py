"""MediaPipe HandLandmarker wrapper (Tasks API) + hand skeleton drawing."""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python import vision

from .config import HAND_LANDMARKER_PATH, HAND_LANDMARKER_URL

HAND_CONNECTIONS = [
    (c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS
]
# Swap the Left/Right labels returned by MediaPipe. The label depends on whether the model
# "perceives" the image as mirrored - and some cameras mirror the image themselves. The easiest
# way to check is with the check_handedness() function and to set the swap_handedness parameter
# in the notebooks.
SWAP_HANDEDNESS = False
SIDE_PL = {"Right": "Right", "Left": "Left"}
SIDE_COLOR = {
    "Right": (255, 150, 0),
    "Left": (180, 105, 255),
}  # BGR: right - blue, left - pink


@dataclass
class Hand:
    side: str  # "Right" / "Left" (the person's hand)
    score: float  # handedness classification confidence
    landmarks: (
        np.ndarray
    )  # (21, 3) coordinates normalized to the image: x, y in [0,1], relative z


def ensure_hand_model() -> None:
    if not HAND_LANDMARKER_PATH.exists():
        HAND_LANDMARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe model -> {HAND_LANDMARKER_PATH}")
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, HAND_LANDMARKER_PATH)


class HandTracker:
    """Detects up to 2 hands in video frames (VIDEO mode, requires monotonically increasing timestamps)."""

    def __init__(
        self,
        num_hands: int = 2,
        min_detection=0.6,
        min_presence=0.5,
        min_tracking=0.5,
        mirrored: bool = True,
        swap_handedness: bool | None = None,
    ):
        """mirrored - whether the frames passed to process() are mirrored (selfie view).
        swap_handedness - swap the Left/Right labels (None -> global SWAP_HANDEDNESS)."""
        ensure_hand_model()
        self.mirrored = mirrored
        self.swap = SWAP_HANDEDNESS if swap_handedness is None else swap_handedness
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(HAND_LANDMARKER_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_presence,
            min_tracking_confidence=min_tracking,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ms = -1

    def process(self, frame_bgr: np.ndarray) -> list[Hand]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.monotonic() - self._t0) * 1000)
        ts = max(ts, self._last_ms + 1)
        self._last_ms = ts
        result = self._landmarker.detect_for_video(image, ts)

        hands: list[Hand] = []
        for lms, handed in zip(result.hand_landmarks, result.handedness):
            side = handed[0].category_name
            if self.swap:
                side = "Left" if side == "Right" else "Right"
            arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            hands.append(Hand(side, float(handed[0].score), arr))

        # If both hands receive the same label, resolve it based on their image positions
        # (in mirrored view, the person's right hand appears on the right side of the screen).
        if len(hands) == 2 and hands[0].side == hands[1].side:
            a, b = sorted(
                hands, key=lambda h: h.landmarks[0, 0]
            )  # a = hand on the left side of the screen
            a.side, b.side = ("Left", "Right") if self.mirrored else ("Right", "Left")
        return hands

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def draw_hand(
    frame, landmarks: np.ndarray, color=(255, 255, 255), thickness=2, highlight=False
):
    """Draw the hand skeleton. highlight=True -> thicker lines and translucent fill."""
    h, w = frame.shape[:2]
    pts = (landmarks[:, :2] * [w, h]).astype(int)
    if highlight:
        overlay = frame.copy()
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(overlay, hull, color)
        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, dst=frame)
        thickness = thickness + 2
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, thickness, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, tuple(p), 3 + (2 if highlight else 0), color, -1, cv2.LINE_AA)


def hand_bbox(frame, landmarks: np.ndarray, pad: int = 20):
    h, w = frame.shape[:2]
    pts = landmarks[:, :2] * [w, h]
    x0, y0 = pts.min(0) - pad
    x1, y1 = pts.max(0) + pad
    return int(max(x0, 0)), int(max(y0, 0)), int(min(x1, w - 1)), int(min(y1, h - 1))


BOX_COLOR = (0, 0, 0)  # frame and label background
BOX_TEXT_COLOR = (255, 255, 255)


def draw_hand_box(
    frame,
    hand: "Hand",
    color=None,
    extra: str = "",
    thickness: int = 2,
    text_color=None,
):
    """Draw a bounding box around the hand with a "Right"/"Left" label
    (+ optional additional text, e.g. gesture name).
    Defaults to a black frame with a white label."""
    color = BOX_COLOR if color is None else color
    text_color = BOX_TEXT_COLOR if text_color is None else text_color
    x0, y0, x1, y1 = hand_bbox(frame, hand.landmarks)
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)
    label = SIDE_PL.get(hand.side, hand.side) + (f": {extra}" if extra else "")
    scale = 0.7 if not extra else 0.9
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    ty = (
        y0 - 6 if y0 - th - 10 >= 0 else y0 + th + 6
    )  # label above the box, or inside if there is not enough space
    cv2.rectangle(frame, (x0, ty - th - 6), (x0 + tw + 10, ty + base), color, -1)
    cv2.putText(
        frame,
        label,
        (x0 + 5, ty - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        text_color,
        2,
        cv2.LINE_AA,
    )

class FpsCounter:
    """Smoothed frames-per-second counter."""

    def __init__(self, alpha: float = 0.1):
        self.alpha, self.fps, self._t = alpha, 0.0, None

    def tick(self) -> float:
        now = time.monotonic()
        if self._t is not None and now > self._t:
            inst = 1.0 / (now - self._t)
            self.fps = (
                inst
                if self.fps == 0
                else (1 - self.alpha) * self.fps + self.alpha * inst
            )
        self._t = now
        return self.fps

    def draw(self, frame, y_from_bottom: int = 30):
        h, w = frame.shape[:2]
        text = f"FPS {self.fps:4.1f}"
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        put_text(frame, text, (w - tw - 15, h - y_from_bottom), (0, 255, 0), 0.7)


def put_text(
    frame, text, org, color=(255, 255, 255), scale=0.8, thickness=2, bg=(0, 0, 0)
):
    """Draw text with a background for readability. Note: cv2 does not support Polish characters - use ASCII."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = org
    if bg is not None:
        cv2.rectangle(frame, (x - 4, y - th - 6), (x + tw + 4, y + base + 2), bg, -1)
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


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
        # Uniform schedule; after a long delay, do not attempt to "catch up" with consecutive frames
        self._next = max(self._next + self.interval, now + 0.5 * self.interval)
        return self.cap.retrieve()

    def release(self):
        self.cap.release()

    def __getattr__(self, name):
        return getattr(self.cap, name)


def open_camera(
    index: int = 0, width: int = 1280, height: int = 720, fps: float | None = None
):
    """fps - frame rate limit (None = unlimited, use the camera's native frame rate)."""
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {index}")
    if fps:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return FpsLimitedCamera(cap, fps)
    return cap


def check_handedness(
    camera: int = 0,
    mirror: bool = True,
    swap_handedness: bool = False,
    fps: float | None = None,
) -> bool:
    """Live preview for checking hand labels. Raise your RIGHT hand: the box should say "Right".
    Keys: s - swap labels, q / ESC / space - exit. Returns the selected swap_handedness value."""
    win = "SlideHand - hand verification"
    cap = open_camera(camera, fps=fps)
    tracker = HandTracker(num_hands=2, mirrored=mirror, swap_handedness=swap_handedness)
    fps = FpsCounter()
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            for h in tracker.process(frame):
                draw_hand(frame, h.landmarks, SIDE_COLOR[h.side])
                draw_hand_box(frame, h)
            put_text(
                frame,
                "Raise your RIGHT hand - the box should say 'Right'",
                (25, 45),
                (0, 220, 255),
                0.9,
            )
            put_text(
                frame,
                f"swap_handedness = {tracker.swap}   |   s - swap, q/space - confirm",
                (25, 90),
                (255, 255, 255),
                0.7,
            )
            fps.tick()
            fps.draw(frame, 20)
            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                tracker.swap = not tracker.swap
            elif key in (ord("q"), 27, ord(" ")):
                break
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)
    print(f"SWAP_HANDEDNESS = {tracker.swap}")
    return tracker.swap
