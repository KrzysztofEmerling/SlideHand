"""Demo na żywo: rozpoznaje gesty wybranych rąk (domyślnie tylko prawej - dominującej).

Po wykryciu gestu nad ręką i w nagłówku pojawia się jego nazwa, a dłoń jest
podświetlona kolorem gestu - przez `display_sec` sekund (domyślnie 2).
Klawisze: q / ESC - wyjście, d - pokaż/ukryj prawdopodobieństwa.
"""

from __future__ import annotations

import time

import cv2

from ..capture.camera import open_camera
from ..capture.tracker import (
    SIDE_PL,
    FpsCounter,
    HandTracker,
    draw_hand,
    draw_hand_box,
    hand_bbox,
    put_text,
)
from ..core.config import DEFAULT_MODEL_NAME, load_gestures
from ..core.model import GestureModel
from .recognizer import GestureRecognizer

WIN = "SlideHand - demo"


def run_demo(
    model_name=DEFAULT_MODEL_NAME,
    camera: int = 0,
    mirror: bool = True,
    swap_handedness: bool = False,
    display_sec: float = 2.0,
    threshold: float = 0.8,
    min_streak: int = 4,
    cooldown: float = 1.0,
    debug: bool = False,
    fps_limit: float | None = None,
    hands=("Right",),
    on_gesture=None,
):
    """model_name - nazwa modelu z models/gestures (bez .keras) lub ścieżka do pliku .keras.
    hands - ręce, których gesty są rozpoznawane, np. ("Right",) lub ("Right", "Left").
    Pozostałe ręce są tylko rysowane na szaro i ignorowane.
    mirror - odbijać obraz z kamery lustrzanie.
    fps_limit - limit FPS (None = bez limitu); powinien być taki sam jak przy nagrywaniu danych.
    on_gesture(side, gesture_id) - opcjonalny callback (np. sterowanie slajdami)."""
    gestures, none_id = load_gestures()
    by_id = {g.id: g for g in gestures}
    model = GestureModel.load(model_name)
    rec = GestureRecognizer(model, none_id, threshold, min_streak, cooldown)
    rec_fps = model.meta.get("recording_fps")
    if rec_fps and (fps_limit or 0) and abs(fps_limit - rec_fps) / rec_fps > 0.15:
        print(
            f"UWAGA: dane nagrano przy ~{rec_fps:.1f} FPS, a limit dema to {fps_limit} FPS - "
            f"gesty będą trwały inaczej niż w nagraniach."
        )
    tracked_sides = set(hands)
    cap = open_camera(camera, fps=fps_limit)
    tracker = HandTracker(num_hands=2, mirrored=mirror, swap_handedness=swap_handedness)
    active: dict[str, tuple[str, float]] = {}  # side -> (gesture_id, czas wyzwolenia)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    fps = FpsCounter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            now = time.monotonic()
            aspect = frame.shape[1] / frame.shape[0]
            detected = tracker.process(frame)
            hands = [h for h in detected if h.side in tracked_sides]
            for h in detected:
                if (
                    h.side not in tracked_sides
                ):  # ręka ignorowana - tylko szary szkielet
                    draw_hand(frame, h.landmarks, (90, 90, 90), thickness=1)

            for h in hands:
                fired = rec.update(h.side, h.landmarks, now, aspect, mirror)
                if fired is not None:
                    active[h.side] = (fired, now)
                    print(
                        f"[{time.strftime('%H:%M:%S')}] {SIDE_PL[h.side]}: {by_id[fired].name}"
                    )
                    if on_gesture:
                        on_gesture(h.side, fired)

            # wygaszanie napisów po display_sec
            for side in list(active):
                if now - active[side][1] > display_sec:
                    del active[side]

            for h in hands:
                g = by_id[active[h.side][0]] if h.side in active else None
                draw_hand(
                    frame,
                    h.landmarks,
                    g.color if g else (230, 230, 230),
                    highlight=g is not None,
                )
                draw_hand_box(
                    frame, h, extra=g.name if g else "", thickness=4 if g else 2
                )
                x0, y0, _, _ = hand_bbox(frame, h.landmarks)
                if debug:
                    for i, (c, p) in enumerate(rec.top(h.side)):
                        put_text(
                            frame,
                            f"{c}: {p:.2f}",
                            (x0, y0 + 25 + 22 * i),
                            (255, 255, 255),
                            0.5,
                        )

            w = frame.shape[1]
            left_x, right_x = (20, w // 2 + 20) if mirror else (w // 2 + 20, 20)
            if len(tracked_sides) == 1:
                left_x = right_x = 20
            for side, x in (("Left", left_x), ("Right", right_x)):
                if side in active:
                    g = by_id[active[side][0]]
                    put_text(
                        frame, f"{SIDE_PL[side]}: {g.name}", (x, 50), g.color, 1.3, 3
                    )

            fps.tick()
            fps.draw(frame, 20)
            put_text(
                frame,
                "q - wyjscie, d - debug",
                (20, frame.shape[0] - 20),
                (200, 200, 200),
                0.5,
            )

            cv2.imshow(WIN, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("d"):
                debug = not debug
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)
