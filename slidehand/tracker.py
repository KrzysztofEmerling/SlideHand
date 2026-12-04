"""Opakowanie MediaPipe HandLandmarker (Tasks API) + rysowanie szkieletu dłoni."""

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
# Zamiana etykiet Lewa/Prawa zwracanych przez MediaPipe. Etykieta zależy od tego, czy model
# "uważa" obraz za lustrzany - a część kamer już sama odbija obraz. Najprościej sprawdzić
# funkcją check_handedness() i ustawić parametr swap_handedness w notatnikach.
SWAP_HANDEDNESS = False
SIDE_PL = {"Right": "Prawa", "Left": "Lewa"}
SIDE_COLOR = {
    "Right": (255, 150, 0),
    "Left": (180, 105, 255),
}  # BGR: prawa - niebieska, lewa - rozowa


@dataclass
class Hand:
    side: str  # "Right" / "Left" (ręka osoby)
    score: float  # pewność klasyfikacji strony
    landmarks: (
        np.ndarray
    )  # (21, 3) współrzędne znormalizowane do obrazu: x, y w [0,1], z względne


def ensure_hand_model() -> None:
    if not HAND_LANDMARKER_PATH.exists():
        HAND_LANDMARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Pobieranie modelu MediaPipe -> {HAND_LANDMARKER_PATH}")
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, HAND_LANDMARKER_PATH)


class HandTracker:
    """Wykrywa do 2 dłoni na klatkach wideo (tryb VIDEO, wymagane rosnące znaczniki czasu)."""

    def __init__(
        self,
        num_hands: int = 2,
        min_detection=0.6,
        min_presence=0.5,
        min_tracking=0.5,
        mirrored: bool = True,
        swap_handedness: bool | None = None,
    ):
        """mirrored - czy klatki podawane do process() są odbite lustrzanie (widok selfie).
        swap_handedness - zamiana etykiet Lewa/Prawa (None -> globalne SWAP_HANDEDNESS)."""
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

        # Gdy obie dłonie dostały tę samą etykietę - rozstrzygnij pozycją na obrazie
        # (w widoku lustrzanym prawa ręka osoby jest po prawej stronie ekranu).
        if len(hands) == 2 and hands[0].side == hands[1].side:
            a, b = sorted(
                hands, key=lambda h: h.landmarks[0, 0]
            )  # a = po lewej stronie ekranu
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
    """Rysuje szkielet dłoni. highlight=True -> grubsze linie i półprzezroczyste wypełnienie."""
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


BOX_COLOR = (0, 0, 0)  # ramka i tło podpisu
BOX_TEXT_COLOR = (255, 255, 255)


def draw_hand_box(
    frame,
    hand: "Hand",
    color=None,
    extra: str = "",
    thickness: int = 2,
    text_color=None,
):
    """Ramka wokół dłoni z podpisem "Prawa"/"Lewa" (+ opcjonalny dopisek, np. nazwa gestu).
    Domyślnie czarna ramka z białym podpisem."""
    color = BOX_COLOR if color is None else color
    text_color = BOX_TEXT_COLOR if text_color is None else text_color
    x0, y0, x1, y1 = hand_bbox(frame, hand.landmarks)
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)
    label = SIDE_PL.get(hand.side, hand.side) + (f": {extra}" if extra else "")
    scale = 0.7 if not extra else 0.9
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    ty = (
        y0 - 6 if y0 - th - 10 >= 0 else y0 + th + 6
    )  # podpis nad ramką, a gdy brak miejsca - w środku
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
    """Wygładzony licznik klatek na sekundę."""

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
    """Tekst z tłem dla czytelności. Uwaga: cv2 nie obsługuje polskich znaków - używaj ASCII."""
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


def check_handedness(
    camera: int = 0,
    mirror: bool = True,
    swap_handedness: bool = False,
    fps: float | None = None,
) -> bool:
    """Podgląd na żywo do sprawdzenia etykiet rąk. Podnieś PRAWĄ rękę: ramka ma mówić "Prawa".
    Klawisze: s - zamień etykiety, q / ESC / spacja - zakończ. Zwraca wybrane swap_handedness."""
    win = "SlideHand - sprawdzenie rak"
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
                "Podnies PRAWA reke - ramka powinna mowic 'Prawa'",
                (25, 45),
                (0, 220, 255),
                0.9,
            )
            put_text(
                frame,
                f"swap_handedness = {tracker.swap}   |   s - zamien, q/spacja - zatwierdz",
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
