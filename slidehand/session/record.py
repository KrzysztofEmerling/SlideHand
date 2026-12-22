"""Session recording: camera + existing model as a teacher, data from the device (ESP32-S3).

The device sends readings over TCP (localhost), while the camera with the gesture model assigns labels:
  * gestures (other than "no gesture"): when the model triggers a gesture (rules as in the demo:
    threshold, min_streak, cooldown), we take the `seq_frames`-frame camera window in which the
    model was most confident, and cut the same time interval from the device stream
    (+ `margin` seconds on both sides),
  * no gesture: like the automatic sequence during data collection - after a random pause from
    `none_gap` we record `seq_frames` camera frames and cut that interval from the device stream.
    The window is rejected if the model triggered a gesture during it or p(gesture) >= `none_reject`.
The window is saved once the device data reaches the end of the interval (see sensor/stream.py).
Output: data/sensor/<session>/samples.npz (windows) and stream.npz (the whole stream), described in sensor/dataset.py.

Keys:
    p        - pause / resume saving (the image and recognition keep running)
    n        - enable / disable "no gesture" recording
    u        - delete the last saved gesture (e.g. a misdetection), "no gesture" stays
    d        - show / hide probabilities
    q / ESC  - quit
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
    SENSOR_MARKER_SEC,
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

WIN = "SlideHand - session recording"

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
    """The last `sec` seconds of all channels, each normalized to its own range.
    marks - intervals (t0, t1, color) of saved windows."""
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
    marker_step: float = SENSOR_MARKER_SEC,
    margin: float = 0.2,
    threshold: float = 0.9,
    min_streak: int = 4,
    cooldown: float = 1.0,
    opposite_cooldown: float = 2.0,
    record_none: bool = True,
    none_gap: tuple[float, float] = (0.2, 1.8),
    none_reject: float = 0.5,
    max_missing_sec: float = 0.5,
    plot_sec: float = 3.0,
    debug: bool = False,
):
    """model_name - the camera model from models/gestures (the teacher).
    hand - the hand observed by the camera ("Right" / "Left"); the window length comes from the model.
    sensor_host / sensor_port - where the device is exposed over TCP.
    sensor_time_col / sensor_time_scale - the device time column and its unit
        (None = reception time on the computer side).
    sensor_offset - device data delay relative to the camera [s] (+ = device is later).
    marker_step - marker interval in the recorded stream [s] (0.5 s by default).
    margin - how many seconds to cut from the stream before and after the camera window.
    threshold / min_streak / cooldown - gesture trigger rules, as in the demo.
    opposite_cooldown - how many seconds after a gesture the opposite direction is ignored [s].
    record_none - whether to record "no gesture" from the start (the n key toggles it).
    none_gap - random pause [s] between "no gesture" trials.
    none_reject - reject a "no gesture" window when p(any gesture) >= this value.
    session_name - an existing session will be appended to (stream saved as stream_2.npz, ...).
    Returns the session directory path."""
    gestures, none_id = load_gestures()
    by_id = {g.id: g for g in gestures}
    model = GestureModel.load(model_name)
    rec = GestureRecognizer(
        model,
        none_id,
        threshold,
        min_streak,
        cooldown,
        opposite_cooldown=opposite_cooldown,
    )
    seq_frames = rec.seq_frames
    none_idx = model.classes.index(none_id) if none_id in model.classes else None
    shown = [g for g in gestures if g.id in model.classes]
    rec_fps = model.meta.get("recording_fps")
    if rec_fps and (fps_limit or 0) and abs(fps_limit - rec_fps) / rec_fps > 0.15:
        print(
            f"WARNING: the model data was recorded at ~{rec_fps:.1f} FPS, but the limit is {fps_limit} FPS."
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
    while stream_path.exists():  # appending to an existing session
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
        "opposite_cooldown": opposite_cooldown,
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
        "marker_step": marker_step,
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

    window: deque = deque(maxlen=seq_frames)  # (landmarks, t) of the latest hand frames
    history: deque = deque(maxlen=min_streak)  # (probability, window landmarks, window times)
    pending: list[dict] = []  # windows waiting for device data to arrive
    marks: deque = deque(maxlen=20)  # saved windows to mark on the plot
    markers: list[float] = []  # marker times [s] from session start, every marker_step
    next_marker = 0.0
    events: list[dict] = []  # saved gesture events (time, label, camera window)
    samples_at_start = len(samples)
    last_seen = -1e9
    paused = False
    none_on = record_none and none_idx is not None
    none_state, none_t, none_lm, none_ts = "wait", 0.0, [], []
    message, message_color, message_t = "", WHITE, -1e9
    active: tuple[str, float] | None = None  # (gesture, time) for hand highlighting
    empty_windows = 0

    def say(text, color):
        nonlocal message, message_color, message_t
        message, message_color, message_t = text, color, time.monotonic()

    def enqueue(lms, ts, label, p, event=None):
        pending.append(
            {
                "label": label,
                "p": p,
                "lms": np.stack(lms),
                "t0": ts[0],
                "t1": ts[-1],
                "event": event,
            }
        )

    def flush(now, force=False):
        """Save windows for which the device has already sent data up to the end of the interval."""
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
                say("No device data in window - skipped", RED)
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
            if w["event"] is not None:
                events.append(w["event"])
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
                raise RuntimeError("No camera image")
            if mirror:
                frame = cv2.flip(frame, 1)
            now = time.monotonic()
            elapsed = now - t_start
            if marker_step > 0:
                while elapsed >= next_marker:
                    markers.append(next_marker)
                    next_marker += marker_step
            H, W = frame.shape[:2]
            aspect = W / H
            meta.setdefault("aspect", aspect)
            detected = tracker.process(frame)
            fps.tick()
            target = next((h for h in detected if h.side == hand), None)

            if target is not None:
                if now - last_seen > rec.max_gap:  # same logic as in the recognizer
                    window.clear()
                    history.clear()
                last_seen = now
                window.append((target.landmarks, now))
                fired = rec.update(hand, target.landmarks, now, aspect, mirror)
                proba = rec.state[hand].attempt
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
                        + ("  (paused - not saved)" if paused else "")
                    )
                    if not paused:
                        cam_t0 = best[2][0] - t_start
                        cam_dur = best[2][-1] - best[2][0]
                        event = {
                            "label": fired,
                            "proba": p,
                            "time": now - t_start,
                            "start": cam_t0,
                            "duration": cam_dur,
                        }
                        enqueue(best[1], best[2], fired, p, event=event)
                        say(
                            f"Saved: {by_id[fired].name}  p={p:.2f}  (u = undo)",
                            GREEN,
                        )

                # --- no gesture: random pause -> seq_frames frames ---
                if none_on and not paused:
                    if none_state == "wait" and now >= none_t:
                        none_state = "record"
                    if none_state == "record":
                        p_gest = 0.0 if proba is None else 1.0 - float(proba[none_idx])
                        if fired is not None or p_gest >= none_reject:
                            none_restart(now)  # there may have been a gesture in the window - reject it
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

            # --- drawing ---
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

            counts = Counter(s.label for s in samples)
            cur_counts = Counter(s.label for s in samples[samples_at_start:])
            panel(frame, 0, 0, W, 92)
            put_text(
                frame,
                f"{'PAUSED' if paused else 'SAVING'}  |  session {session}  |  "
                f"model {model_name}  |  hand {SIDE_PL[hand]}",
                (20, 34),
                ORANGE if paused else GREEN,
                0.8,
                2,
                bg=None,
            )
            put_text(
                frame,
                f"Session: {elapsed:6.1f} s   |   swipe_left: "
                f"{cur_counts.get('swipe_left', 0)}   swipe_right: "
                f"{cur_counts.get('swipe_right', 0)}",
                (20, 74),
                WHITE,
                0.7,
                2,
                bg=None,
            )

            row_h, y0 = 34, 105
            panel(frame, 0, y0, 470, y0 + 60 + row_h * (len(shown) + 4))
            for text, x in (("GESTURE", 15), ("SESSION", 262), ("TOTAL", 360)):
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
                dev = f"Device: {hz:.0f} Hz, {sensor.channels or 0} channels"
            else:
                dev = "Device: DISCONNECTED"
            info = [
                (dev, GREEN if sensor.alive and hz > 0 else RED),
                (
                    f"No gesture: {'ON' if none_on else 'OFF'}   window {seq_frames} frames",
                    GRAY,
                ),
                ("p: pause   n: no gesture on/off   u: undo", GRAY),
                ("d: debug   q: quit", GRAY),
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
                100,
                pw,
                ph,
                marks,
            )

            if none_on and not paused and none_state == "record":
                progress_bar(
                    frame, len(none_lm) / seq_frames, GREEN, "Recording: no gesture"
                )
            if target is None:
                put_text(
                    frame,
                    f"Show {SIDE_PL[hand].upper()} hand",
                    (W // 2 - 100, H - 40),
                    ORANGE,
                    0.8,
                )
            if not sensor.alive:
                put_text(
                    frame,
                    "No connection to the device!",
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
                # the last GESTURE (not "no gesture", which may have been saved in the meantime)
                pend = [w for w in pending if w["label"] != none_id]
                idx = [i for i, s in enumerate(samples) if s.label != none_id]
                if pend:
                    pending.remove(pend[-1])
                    say(f"Deleted: {by_id[pend[-1]['label']].name}", ORANGE)
                elif idx:
                    s = samples.pop(idx[-1])
                    if events:
                        events.pop()
                    save_samples(samples_path, samples)
                    say(f"Deleted: {by_id[s.label].name}", ORANGE)
            elif key == ord("d"):
                debug = not debug
    finally:
        session_duration = time.monotonic() - t_start
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)
        # pull data for the last windows, save the entire stream and the meta file
        deadline = time.monotonic() + 1.5
        while pending and sensor.alive and time.monotonic() < deadline:
            time.sleep(0.05)
            flush(time.monotonic())
        flush(time.monotonic(), force=True)
        sensor.close()
        t, v = sensor.snapshot()
        if marker_step > 0:
            while next_marker <= session_duration:
                markers.append(next_marker)
                next_marker += marker_step
        save_stream(
            stream_path,
            t - sensor_offset - t_start,
            v,
            markers=markers,
            gesture_times=[e["time"] for e in events],
            gesture_labels=[e["label"] for e in events],
            gesture_proba=[e["proba"] for e in events],
            gesture_starts=[e["start"] for e in events],
            gesture_durations=[e["duration"] for e in events],
        )
        event_counts = Counter(e["label"] for e in events)
        meta.update(
            channels=sensor.channels,
            stream_readings=len(t),
            stream_hz=round((len(t) - 1) / (t[-1] - t[0]), 1) if len(t) > 1 else 0,
            skipped_lines=sensor.skipped,
            duration_sec=round(session_duration, 3),
            marker_count=len(markers),
            gesture_events=len(events),
            gesture_counts=dict(event_counts),
        )
        meta_path.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    session_counts = Counter(s.label for s in samples[samples_at_start:])
    print(f"Session {session}: {len(samples)} windows -> {samples_path}")
    print(dict(Counter(s.label for s in samples)))
    print(
        f"Duration: {session_duration:.1f} s, markers: {len(markers)} every "
        f"{marker_step:g} s, swipe_left: {session_counts.get('swipe_left', 0)}, "
        f"swipe_right: {session_counts.get('swipe_right', 0)}"
    )
    print(
        f"Stream: {len(t)} readings, {meta['stream_hz']} Hz, "
        f"{sensor.channels} channels -> {stream_path}"
    )
    if empty_windows:
        print(f"WARNING: {empty_windows} windows without device data were skipped.")
    return session_dir
