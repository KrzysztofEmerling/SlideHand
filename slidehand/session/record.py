"""Nagrywanie sesji: kamera + istniejący model jako nauczyciel, dane z urządzenia (ESP32-S3).

Urządzenie wysyła odczyty po TCP (localhost), kamera z modelem gestów wyznacza etykiety:
  * gesty (poza "brak gestu"): gdy model wyzwoli gest (reguły jak w demie: threshold,
    min_streak, cooldown), bierzemy okno `seq_frames` klatek kamery, w którym model był
    najbardziej pewny, i wycinamy ze strumienia urządzenia ten sam przedział czasu
    (+ `margin` sekund z obu stron),
  * brak gestu: jak seria automatyczna przy zbieraniu danych - po losowej przerwie z `none_gap`
    nagrywamy `seq_frames` klatek kamery i wycinamy ten przedział ze strumienia urządzenia.
    Okno jest odrzucane, jeśli w trakcie model wyzwolił gest albo p(gest) >= `none_reject`.
Okno jest zapisywane, gdy dane z urządzenia dojdą do końca przedziału (zob. sensor/stream.py).
Zapis: data/sensor/<sesja>/samples.npz (okna) i stream.npz (cały strumień), opis w sensor/dataset.py.

Klawisze:
    p        - pauza / wznowienie zapisu (obraz i rozpoznawanie działają dalej)
    n        - włącz / wyłącz nagrywanie "brak gestu"
    u        - usuń ostatnio zapisany gest (np. błędnie rozpoznany), "brak gestu" zostaje
    d        - pokaż / ukryj prawdopodobieństwa
    q / ESC  - zakończ
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter, deque
from datetime import datetime

import cv2
import numpy as np

from ..capture.camera import open_camera
from ..capture.tracker import (
    SIDE_PL,
    FpsCounter,
    HandTracker,
    draw_hand,
    draw_hand_box,
    hand_bbox,
    panel,
    progress_bar,
    put_text,
)
from ..core.config import (
    DEFAULT_MODEL_NAME,
    SENSOR_DIR,
    SENSOR_HOST,
    SENSOR_PORT,
    load_gestures,
)
from ..core.model import GestureModel
from ..live.recognizer import GestureRecognizer
from ..sensor.dataset import (
    SensorSample,
    load_all_sensor,
    load_samples,
    save_samples,
    save_stream,
)
from ..sensor.stream import SensorStream

WIN = "SlideHand - nagrywanie sesji"

GREEN = (0, 220, 0)
ORANGE = (0, 140, 255)
RED = (0, 0, 230)
WHITE = (255, 255, 255)
GRAY = (200, 200, 200)
PLOT_COLORS = [
    (255, 150, 0),
    (0, 200, 0),
    (0, 120, 255),
    (220, 0, 220),
    (0, 220, 220),
    (200, 200, 200),
]


def _draw_plot(frame, t, v, t_now, sec, x0, y0, w, h, marks=()):
    """Ostatnie `sec` sekund wszystkich kanałów, każdy znormalizowany do swojego zakresu.
    marks - przedziały (t0, t1, kolor) zapisanych okien."""
    panel(frame, x0, y0, x0 + w, y0 + h, 0.7)
    for a, b, color in marks:
        xa = int(x0 + w * (1 - (t_now - a) / sec))
        xb = int(x0 + w * (1 - (t_now - b) / sec))
        if xb >= x0:
            cv2.rectangle(frame, (max(xa, x0), y0), (min(xb, x0 + w), y0 + h), color, 2)
    if len(t) < 2:
        return
    xs = (x0 + w * (1 - (t_now - t) / sec)).astype(np.int32)
    for c in range(v.shape[1]):
        col = v[:, c]
        lo, hi = float(col.min()), float(col.max())
        ys = y0 + h - 5 - ((col - lo) / max(hi - lo, 1e-6) * (h - 10))
        pts = np.stack([xs, ys.astype(np.int32)], 1)
        color = PLOT_COLORS[c % len(PLOT_COLORS)]
        cv2.polylines(frame, [pts], False, color, 1, cv2.LINE_AA)


def run_session(
    model_name=DEFAULT_MODEL_NAME,
    camera: int = 0,
    hand: str = "Right",
    mirror: bool = True,
    swap_handedness: bool = False,
    fps_limit: float | None = None,
    session_name: str | None = None,
    sensor_host: str = SENSOR_HOST,
    sensor_port: int = SENSOR_PORT,
    sensor_time_col: int | None = None,
    sensor_time_scale: float = 1e-3,
    sensor_offset: float = 0.0,
    margin: float = 0.2,
    threshold: float = 0.9,
    min_streak: int = 4,
    cooldown: float = 1.0,
    record_none: bool = True,
    none_gap: tuple[float, float] = (0.2, 1.8),
    none_reject: float = 0.5,
    max_missing_sec: float = 0.5,
    plot_sec: float = 3.0,
    debug: bool = False,
):
    """model_name - model kamery z models/gestures (nauczyciel).
    hand - ręka obserwowana kamerą ("Right" / "Left"); długość okna bierzemy z modelu.
    sensor_host / sensor_port - gdzie urządzenie jest wystawione po TCP.
    sensor_time_col / sensor_time_scale - kolumna z czasem urządzenia i jej jednostka
        (None = czas odbioru po stronie komputera).
    sensor_offset - opóźnienie danych urządzenia względem kamery [s] (+ = urządzenie później).
    margin - ile sekund dociąć ze strumienia przed i po oknie kamery.
    threshold / min_streak / cooldown - reguły wyzwolenia gestu, jak w demie.
    record_none - czy od startu nagrywać "brak gestu" (klawisz n przełącza).
    none_gap - losowa przerwa [s] między próbami "brak gestu".
    none_reject - odrzuć okno "brak gestu", gdy p(dowolny gest) >= tej wartości.
    session_name - istniejąca sesja zostanie uzupełniona (strumień jako stream_2.npz, ...).
    Zwraca ścieżkę katalogu sesji."""
    gestures, none_id = load_gestures()
    by_id = {g.id: g for g in gestures}
    model = GestureModel.load(model_name)
    rec = GestureRecognizer(model, none_id, threshold, min_streak, cooldown)
    seq_frames = rec.seq_frames
    none_idx = model.classes.index(none_id) if none_id in model.classes else None
    shown = [g for g in gestures if g.id in model.classes]
    rec_fps = model.meta.get("recording_fps")
    if rec_fps and (fps_limit or 0) and abs(fps_limit - rec_fps) / rec_fps > 0.15:
        print(
            f"UWAGA: dane modelu nagrano przy ~{rec_fps:.1f} FPS, a limit to {fps_limit} FPS."
        )

    session = session_name or datetime.now().strftime("sensor_%Y%m%d_%H%M%S")
    session_dir = SENSOR_DIR / session
    samples_path = session_dir / "samples.npz"
    samples: list[SensorSample] = (
        load_samples(samples_path, session) if samples_path.exists() else []
    )
    previous = (
        Counter(s.label for s in load_all_sensor() if s.session != session)
        if SENSOR_DIR.exists()
        else Counter()
    )
    stream_path, part = session_dir / "stream.npz", 1
    while stream_path.exists():  # dogrywka do istniejącej sesji
        part += 1
        stream_path = session_dir / f"stream_{part}.npz"
    meta_path = session_dir / ("meta.json" if part == 1 else f"meta_{part}.json")
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": str(model_name),
        "model_classes": model.classes,
        "threshold": threshold,
        "min_streak": min_streak,
        "cooldown": cooldown,
        "seq_frames": seq_frames,
        "margin": margin,
        "none_gap": list(none_gap),
        "none_reject": none_reject,
        "hand": hand,
        "mirrored": mirror,
        "swap_handedness": swap_handedness,
        "fps_limit": fps_limit,
        "sensor": f"tcp://{sensor_host}:{sensor_port}",
        "sensor_time_col": sensor_time_col,
        "sensor_time_scale": sensor_time_scale,
        "sensor_offset": sensor_offset,
        "stream_file": stream_path.name,
    }

    sensor = SensorStream(
        sensor_host,
        sensor_port,
        time_col=sensor_time_col,
        time_scale=sensor_time_scale,
    )
    cap = open_camera(camera, fps=fps_limit)
    tracker = HandTracker(num_hands=2, mirrored=mirror, swap_handedness=swap_handedness)
    fps = FpsCounter()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    t_start = time.monotonic()

    window: deque = deque(maxlen=seq_frames)  # (landmarks, t) ostatnich klatek ręki
    history: deque = deque(maxlen=min_streak)  # (proba, landmarks okna, czasy okna)
    pending: list[dict] = []  # okna czekające, aż dojdą dane z urządzenia
    marks: deque = deque(maxlen=20)  # zapisane okna do zaznaczenia na wykresie
    last_seen = -1e9
    paused = False
    none_on = record_none and none_idx is not None
    none_state, none_t, none_lm, none_ts = "wait", 0.0, [], []
    message, message_color, message_t = "", WHITE, -1e9
    active: tuple[str, float] | None = None  # (gest, czas) do podświetlenia ręki
    empty_windows = 0

    def say(text, color):
        nonlocal message, message_color, message_t
        message, message_color, message_t = text, color, time.monotonic()

    def enqueue(lms, ts, label, p):
        pending.append(
            {"label": label, "p": p, "lms": np.stack(lms), "t0": ts[0], "t1": ts[-1]}
        )

    def flush(now, force=False):
        """Zapisz okna, dla których urządzenie przysłało już dane do końca przedziału."""
        nonlocal empty_windows
        last = sensor.last_time()
        done = []
        for w in pending:
            a = w["t0"] - margin + sensor_offset
            b = w["t1"] + margin + sensor_offset
            if not force and (last is None or last < b) and now < b + 1.0:
                continue
            done.append(w)
            t, v = sensor.window(a, b)
            if len(t) == 0:
                empty_windows += 1
                say("Brak danych z urzadzenia w oknie - pominieto", RED)
                continue
            samples.append(
                SensorSample(
                    v,
                    t - sensor_offset - w["t0"],
                    w["label"],
                    w["p"],
                    w["t0"] - t_start,
                    w["t1"] - w["t0"],
                    w["lms"],
                    session,
                )
            )
            g = by_id.get(w["label"])
            marks.append((w["t0"], w["t1"], g.color if g else WHITE))
        if done:
            for w in done:
                pending.remove(w)
            save_samples(samples_path, samples)

    def none_restart(now):
        nonlocal none_state, none_t, none_lm, none_ts
        none_state, none_lm, none_ts = "wait", [], []
        none_t = now + random.uniform(*none_gap)

    none_restart(time.monotonic())

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Brak obrazu z kamery")
            if mirror:
                frame = cv2.flip(frame, 1)
            now = time.monotonic()
            H, W = frame.shape[:2]
            aspect = W / H
            detected = tracker.process(frame)
            fps.tick()
            target = next((h for h in detected if h.side == hand), None)

            if target is not None:
                if now - last_seen > rec.max_gap:  # ta sama logika co w recognizerze
                    window.clear()
                    history.clear()
                last_seen = now
                window.append((target.landmarks, now))
                fired = rec.update(hand, target.landmarks, now, aspect, mirror)
                proba = rec.state[hand].proba
                if proba is not None:
                    lms, ts = zip(*window)
                    history.append((proba, lms, ts))

                if fired is not None:
                    active = (fired, now)
                    ki = model.classes.index(fired)
                    best = max(history, key=lambda h: h[0][ki])
                    p = float(best[0][ki])
                    print(
                        f"[{time.strftime('%H:%M:%S')}] {by_id[fired].name} p={p:.2f}"
                        + ("  (pauza - nie zapisano)" if paused else "")
                    )
                    if not paused:
                        enqueue(best[1], best[2], fired, p)
                        say(
                            f"Zapisano: {by_id[fired].name}  p={p:.2f}  (u = cofnij)",
                            GREEN,
                        )

                # --- brak gestu: losowa przerwa -> seq_frames klatek ---
                if none_on and not paused:
                    if none_state == "wait" and now >= none_t:
                        none_state = "record"
                    if none_state == "record":
                        p_gest = 0.0 if proba is None else 1.0 - float(proba[none_idx])
                        if fired is not None or p_gest >= none_reject:
                            none_restart(now)  # w oknie mógł być gest - odrzucamy
                        else:
                            none_lm.append(target.landmarks)
                            none_ts.append(now)
                            if len(none_lm) >= seq_frames:
                                enqueue(none_lm, none_ts, none_id, 1.0 - p_gest)
                                none_restart(now)
            elif none_state == "record" and now - last_seen > max_missing_sec:
                none_restart(now)

            flush(now)
            if active and now - active[1] > 1.5:
                active = None

            # --- rysowanie ---
            for h in detected:
                if h is not target:
                    draw_hand(frame, h.landmarks, (90, 90, 90), thickness=1)
            if target is not None:
                g = by_id[active[0]] if active else None
                if g:
                    color = g.color
                else:
                    color = GREEN if none_state == "record" else (230, 230, 230)
                draw_hand(frame, target.landmarks, color, highlight=g is not None)
                draw_hand_box(
                    frame, target, extra=g.name if g else "", thickness=4 if g else 2
                )
                if debug:
                    x0, y0, _, _ = hand_bbox(frame, target.landmarks)
                    for i, (c, p) in enumerate(rec.top(hand)):
                        put_text(
                            frame, f"{c}: {p:.2f}", (x0, y0 + 25 + 22 * i), WHITE, 0.5
                        )

            panel(frame, 0, 0, W, 60)
            put_text(
                frame,
                f"{'PAUZA' if paused else 'ZAPIS'}  |  sesja {session}  |  "
                f"model {model_name}  |  reka {SIDE_PL[hand]}",
                (20, 40),
                ORANGE if paused else GREEN,
                0.8,
                2,
                bg=None,
            )

            counts = Counter(s.label for s in samples)
            row_h, y0 = 34, 75
            panel(frame, 0, y0, 470, y0 + 60 + row_h * (len(shown) + 4))
            for text, x in (("GEST", 15), ("SESJA", 262), ("LACZNIE", 360)):
                put_text(frame, text, (x, y0 + 28), GRAY, 0.55, 1, bg=None)
            for i, g in enumerate(shown):
                y = y0 + 60 + row_h * i
                total = counts[g.id] + previous[g.id]
                put_text(frame, g.name[:18], (15, y), g.color, 0.6, 1, bg=None)
                put_text(frame, str(counts[g.id]), (270, y), WHITE, 0.6, 1, bg=None)
                put_text(frame, str(total), (380, y), WHITE, 0.6, 1, bg=None)
            y = y0 + 60 + row_h * len(shown) + 5
            hz = sensor.rate()
            if sensor.alive:
                dev = f"Urzadzenie: {hz:.0f} Hz, {sensor.channels or 0} kanalow"
            else:
                dev = "Urzadzenie: ROZLACZONE"
            info = [
                (dev, GREEN if sensor.alive and hz > 0 else RED),
                (
                    f"Brak gestu: {'WL' if none_on else 'WYL'}   okno {seq_frames} klatek",
                    GRAY,
                ),
                ("p: pauza   n: brak gestu wl/wyl   u: cofnij", GRAY),
                ("d: debug   q: koniec", GRAY),
            ]
            for k, (text, col) in enumerate(info):
                put_text(frame, text, (15, y + 26 * k), col, 0.5, 1, bg=None)

            pw, ph = min(520, W // 2), 150
            t_plot, v_plot = sensor.window(
                now - plot_sec + sensor_offset, now + sensor_offset
            )
            _draw_plot(
                frame,
                t_plot - sensor_offset,
                v_plot,
                now,
                plot_sec,
                W - pw - 10,
                70,
                pw,
                ph,
                marks,
            )

            if none_on and not paused and none_state == "record":
                progress_bar(
                    frame, len(none_lm) / seq_frames, GREEN, "Nagrywanie: brak gestu"
                )
            if target is None:
                put_text(
                    frame,
                    f"Pokaz {SIDE_PL[hand].upper()} reke",
                    (W // 2 - 100, H - 40),
                    ORANGE,
                    0.8,
                )
            if not sensor.alive:
                put_text(
                    frame,
                    "Brak polaczenia z urzadzeniem!",
                    (W // 2 - 220, H // 2),
                    RED,
                    1.0,
                )
            if now - message_t < 1.5:
                put_text(frame, message, (W // 2 - 250, H - 80), message_color, 0.8)

            fps.draw(frame, 45)
            cv2.imshow(WIN, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("p"):
                paused = not paused
                none_restart(now)
            elif key == ord("n") and none_idx is not None:
                none_on = not none_on
                none_restart(now)
            elif key == ord("u"):
                # ostatni GEST (nie "brak gestu", który mógł się zapisać w międzyczasie)
                pend = [w for w in pending if w["label"] != none_id]
                idx = [i for i, s in enumerate(samples) if s.label != none_id]
                if pend:
                    pending.remove(pend[-1])
                    say(f"Usunieto: {by_id[pend[-1]['label']].name}", ORANGE)
                elif idx:
                    s = samples.pop(idx[-1])
                    save_samples(samples_path, samples)
                    say(f"Usunieto: {by_id[s.label].name}", ORANGE)
            elif key == ord("d"):
                debug = not debug
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)
        # dociągnij dane dla ostatnich okien, zapisz cały strumień i meta
        deadline = time.monotonic() + 1.5
        while pending and sensor.alive and time.monotonic() < deadline:
            time.sleep(0.05)
            flush(time.monotonic())
        flush(time.monotonic(), force=True)
        sensor.close()
        t, v = sensor.snapshot()
        save_stream(stream_path, t - sensor_offset - t_start, v)
        meta.update(
            channels=sensor.channels,
            stream_readings=len(t),
            stream_hz=round((len(t) - 1) / (t[-1] - t[0]), 1) if len(t) > 1 else 0,
            skipped_lines=sensor.skipped,
        )
        meta_path.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print(f"Sesja {session}: {len(samples)} okien -> {samples_path}")
    print(dict(Counter(s.label for s in samples)))
    print(
        f"Strumień: {len(t)} odczytów, {meta['stream_hz']} Hz, "
        f"{sensor.channels} kanałów -> {stream_path}"
    )
    if empty_windows:
        print(f"UWAGA: {empty_windows} okien bez danych z urządzenia pominięto.")
    return session_dir
