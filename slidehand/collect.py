"""Interactive data collection: gesture selection menu + snapshot with the spacebar.

Only the dominant hand (`hand`, right by default) is recorded. The window displays a menu listing
gestures and counters for recorded trials. Select a gesture, press SPACE -> `delay_sec` countdown (yellow bar) -> record `seq_frames` frames
with the detected hand (green bar) -> return to the menu. Each trial is saved immediately
to data/raw/<session>/samples.npz.

Keys:
    1-9 / arrows / w,s  - select gesture
    space               - record a trial (during countdown: cancel)
    a                   - automatic "no gesture" sequence: auto_count trials with a random
                          pause of auto_gap (sec.) between them; space/a - interrupt
    u                   - delete the last trial from this session
    q / ESC             - exit
"""

from __future__ import annotations

import random
import time
from collections import Counter
from datetime import datetime

import cv2
import numpy as np

from .config import RAW_DIR, SEQ_FRAMES, Gesture
from .dataset import Sample, load_all, load_series, save_series, write_session_meta
from .tracker import (
    SIDE_PL,
    FpsCounter,
    Hand,
    HandTracker,
    draw_hand,
    draw_hand_box,
    open_camera,
    put_text,
)

WIN = "SlideHand - data collection"

GREEN = (0, 220, 0)
YELLOW = (0, 220, 255)
ORANGE = (0, 140, 255)
GRAY = (150, 150, 150)
WHITE = (255, 255, 255)

KEYS_UP = {ord("w"), 65362, 2490368, 0x260000}
KEYS_DOWN = {ord("s"), 65364, 2621440, 0x280000}


def _pick_hand(hands: list[Hand], side: str) -> Hand | None:
    """Only the hand labeled as `side` - the other hand will never be included in the data."""
    for h in hands:
        if h.side == side:
            return h
    return None


def _progress_bar(frame, frac, color, label=""):
    h, w = frame.shape[:2]
    frac = min(max(frac, 0.0), 1.0)
    cv2.rectangle(frame, (0, h - 26), (w, h), (40, 40, 40), -1)
    cv2.rectangle(frame, (0, h - 26), (int(w * frac), h), color, -1)
    if label:
        put_text(frame, label, (12, h - 6), (0, 0, 0), 0.6, 2, bg=None)


def _panel(frame, x0, y0, x1, y1, alpha=0.55):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (20, 20, 20), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, dst=frame)


def run_collection(
    gestures: list[Gesture],
    seq_frames: int = SEQ_FRAMES,
    delay_sec: float = 1.5,
    hand: str = "Right",
    mirror: bool = True,
    swap_handedness: bool = False,
    max_missing_sec: float = 0.5,
    camera: int = 0,
    fps_limit: float | None = None,
    session_name: str | None = None,
    auto_gesture_id: str = "none",
    auto_count: int = 20,
    auto_gap: tuple[float, float] = (0.2, 1.8),
):
    """seq_frames - number of frames (with the hand detected) in one trial.
    hand - hand to record: "Right" (right, default) or "Left".
    delay_sec - snapshot delay after pressing the spacebar.
    fps_limit - camera FPS limit (None = no limit); use the same value in the demo.
    max_missing_sec - abort the trial if the hand is not visible for longer than this number of seconds.
    session_name - an existing session will be appended to.
    auto_gesture_id / auto_count / auto_gap - automatic sequence (key 'a'): this many trials of gesture
    auto_gesture_id for the selected hand, with a random pause from the auto_gap interval [s] between trials.
    Returns the session directory path."""
    session = session_name or datetime.now().strftime("session_%Y%m%d_%H%M%S")
    session_dir = RAW_DIR / session
    samples_path = session_dir / "samples.npz"
    samples: list[Sample] = (
        load_series(samples_path, session) if samples_path.exists() else []
    )
    previous = (
        Counter(s.label for s in load_all() if s.session != session and s.hand == hand)
        if RAW_DIR.exists()
        else Counter()
    )
    write_session_meta(
        session_dir,
        {
            "created": datetime.now().isoformat(timespec="seconds"),
            "gestures": [g.id for g in gestures],
            "seq_frames": seq_frames,
            "delay_sec": delay_sec,
            "hand": hand,
            "mirrored": mirror,
            "swap_handedness": swap_handedness,
            "fps_limit": fps_limit,
        },
    )

    cap = open_camera(camera, fps=fps_limit)
    tracker = HandTracker(num_hands=2, mirrored=mirror, swap_handedness=swap_handedness)
    fps = FpsCounter()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    auto_idx = next(
        (i for i, gg in enumerate(gestures) if gg.id == auto_gesture_id), None
    )
    sel, side = 0, hand
    state = "menu"  # menu | countdown | record | message | auto_wait | auto_record
    auto_done, auto_wait = 0, 0.0
    t_state = time.monotonic()
    rec_lm, rec_t, last_hand_t = [], [], 0.0
    message, message_color = "", WHITE
    side_checks = Counter()

    def set_state(s):
        nonlocal state, t_state
        state, t_state = s, time.monotonic()

    def show_message(text, color):
        nonlocal message, message_color
        message, message_color = text, color
        set_state("message")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("No camera image")
            if mirror:
                frame = cv2.flip(frame, 1)
            now = time.monotonic()
            hands = tracker.process(frame)
            fps.tick()
            H, W = frame.shape[:2]
            g = gestures[sel]
            target = _pick_hand(hands, side)
            elapsed = now - t_state

            if state == "countdown" and elapsed >= delay_sec:
                rec_lm, rec_t, last_hand_t = [], [], now
                set_state("record")
            elif state == "record":
                if len(hands) == 1:
                    side_checks["match" if hands[0].side == side else "mismatch"] += 1
                if target is not None:
                    rec_lm.append(target.landmarks)
                    rec_t.append(now)
                    last_hand_t = now
                elif now - last_hand_t > max_missing_sec:
                    show_message("Hand lost - trial rejected", ORANGE)
                if state == "record" and len(rec_lm) >= seq_frames:
                    t = np.array(rec_t) - rec_t[0]
                    samples.append(
                        Sample(
                            np.stack(rec_lm), t, g.id, side, W / H, mirror, session, 0
                        )
                    )
                    save_series(samples_path, samples)
                    show_message(
                        f"Saved: {g.name} / {SIDE_PL[side]}  ({t[-1]:.1f} s)", GREEN
                    )
            elif state == "message" and elapsed > 1.0:
                set_state("menu")
            elif state == "auto_wait" and elapsed >= auto_wait:
                rec_lm, rec_t, last_hand_t = [], [], now
                set_state("auto_record")
            elif state == "auto_record":
                if target is not None:
                    rec_lm.append(target.landmarks)
                    rec_t.append(now)
                    last_hand_t = now
                elif (
                    now - last_hand_t > max_missing_sec
                ): 
                    auto_wait = random.uniform(*auto_gap)
                    set_state("auto_wait")
                if state == "auto_record" and len(rec_lm) >= seq_frames:
                    t = np.array(rec_t) - rec_t[0]
                    samples.append(
                        Sample(
                            np.stack(rec_lm),
                            t,
                            gestures[auto_idx].id,
                            side,
                            W / H,
                            mirror,
                            session,
                            0,
                        )
                    )
                    save_series(samples_path, samples)
                    auto_done += 1
                    if auto_done >= auto_count:
                        show_message(
                            f"Automatic sequence completed: {auto_done} trials", GREEN
                        )
                    else:
                        auto_wait = random.uniform(*auto_gap)
                        set_state("auto_wait")

            for h in hands:
                recording = state in ("record", "auto_record")
                active = h is target and state in (
                    "countdown",
                    "record",
                    "auto_wait",
                    "auto_record",
                )
                color = (GREEN if recording else YELLOW) if active else GRAY
                draw_hand(frame, h.landmarks, color, highlight=active and recording)
                draw_hand_box(frame, h)

            _panel(frame, 0, 0, W, 95)
            put_text(
                frame,
                f"{g.name}  -  hand {SIDE_PL[side].upper()}",
                (20, 40),
                g.color,
                1.1,
                2,
                bg=None,
            )
            put_text(frame, g.instruction, (20, 78), WHITE, 0.6, 1, bg=None)

            # menu on the left
            counts = Counter(s.label for s in samples if s.hand == side)
            row_h, x0, y0 = 34, 0, 110
            _panel(frame, x0, y0, 470, y0 + 60 + row_h * (len(gestures) + 5))
            for text, x in (("GESTURE", 15), ("SESSION", 262), ("TOTAL", 360)):
                put_text(frame, text, (x, y0 + 28), (200, 200, 200), 0.55, 1, bg=None)
            for i, gg in enumerate(gestures):
                y = y0 + 60 + row_h * i
                if i == sel:
                    cv2.rectangle(frame, (5, y - 24), (465, y + 8), gg.color, 2)
                put_text(
                    frame,
                    f"{i + 1}  {gg.name[:16]:16s}",
                    (15, y),
                    WHITE if i == sel else (200, 200, 200),
                    0.6,
                    1,
                    bg=None,
                )
                put_text(frame, str(counts[gg.id]), (270, y), WHITE, 0.6, 1, bg=None)
                put_text(
                    frame,
                    str(counts[gg.id] + previous[gg.id]),
                    (380, y),
                    WHITE,
                    0.6,
                    1,
                    bg=None,
                )
            y = y0 + 60 + row_h * len(gestures) + 5
            fps_now = max(fps.fps, 1e-3)
            info = [
                f"Recording hand: {SIDE_PL[side].upper()}",
                f"Trial: {seq_frames} frames ~ {seq_frames / fps_now:.1f} s, delay {delay_sec:.1f} s",
                "1-9,w/s: gesture   SPACE: record",
                f"a: auto-sequence '{gestures[auto_idx].name if auto_idx is not None else '-'}' x{auto_count}",
                "u: delete last   q: exit",
            ]
            for k, text in enumerate(info):
                put_text(
                    frame, text, (15, y + 26 * k), (200, 200, 200), 0.5, 1, bg=None
                )

            if state == "countdown":
                _progress_bar(
                    frame,
                    elapsed / delay_sec,
                    YELLOW,
                    f"Get ready... {delay_sec - elapsed:.1f} s",
                )
            elif state == "record":
                cv2.rectangle(frame, (0, 0), (W - 1, H - 1), GREEN, 10)
                _progress_bar(
                    frame,
                    len(rec_lm) / seq_frames,
                    GREEN,
                    f"RECORDING  {len(rec_lm)}/{seq_frames} frames",
                )
                if target is None:
                    put_text(
                        frame, "Hand not visible!", (W // 2 - 120, H // 2), ORANGE, 1.0
                    )
            elif state in ("auto_wait", "auto_record"):
                part = len(rec_lm) / seq_frames if state == "auto_record" else 0.0
                _progress_bar(
                    frame,
                    (auto_done + part) / auto_count,
                    GREEN,
                    f"AUTO: {gestures[auto_idx].name} / {SIDE_PL[side]}  {auto_done}/{auto_count}"
                    "   (space = interrupt)",
                )
                if state == "auto_record" and target is None:
                    put_text(
                        frame, "Hand not visible!", (W // 2 - 120, H // 2), ORANGE, 1.0
                    )
            elif state == "message":
                put_text(frame, message, (W // 2 - 250, H - 40), message_color, 0.8)
            else:
                hint = (
                    "SPACE = record"
                    if target is not None
                    else f"Show {SIDE_PL[side].upper()} hand"
                )
                if target is None and hands:
                    put_text(
                        frame,
                        f"Only the hand labeled {SIDE_PL[hands[0].side].upper()} is visible"
                        " - if this is your right hand, set SWAP_HANDEDNESS",
                        (W // 2 - 330, H - 80),
                        ORANGE,
                        0.6,
                    )
                put_text(
                    frame,
                    hint,
                    (W // 2 - 100, H - 40),
                    YELLOW if target is not None else ORANGE,
                    0.8,
                )

            fps.draw(frame, 45)
            cv2.imshow(WIN, frame)

            key = cv2.waitKeyEx(1)
            if key == -1:
                continue
            k8 = key & 0xFF
            if k8 in (ord("q"), 27):
                break
            if state == "countdown" and k8 == ord(" "):
                set_state("menu")  # cancellation
                continue
            if state in ("auto_wait", "auto_record") and k8 in (ord(" "), ord("a")):
                show_message(
                    f"Sequence interrupted: saved {auto_done}/{auto_count}", ORANGE
                )
                continue
            if state not in ("menu", "message"):
                continue
            if ord("1") <= k8 <= ord("9") and k8 - ord("1") < len(gestures):
                sel = k8 - ord("1")
            elif key in KEYS_UP:
                sel = (sel - 1) % len(gestures)
            elif key in KEYS_DOWN:
                sel = (sel + 1) % len(gestures)
            elif k8 == ord("u"):
                if samples:
                    s = samples.pop()
                    save_series(samples_path, samples)
                    show_message(f"Deleted: {s.label} / {SIDE_PL[s.hand]}", ORANGE)
            elif k8 == ord(" "):
                set_state("countdown")
            elif k8 == ord("a"):
                if auto_idx is None:
                    show_message(
                        f"Gesture '{auto_gesture_id}' not found in configuration", ORANGE
                    )
                else:
                    sel, auto_done, auto_wait = (
                        auto_idx,
                        0,
                        delay_sec,
                    )  # first trial after delay_sec
                    set_state("auto_wait")
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)

    print(f"Session {session}: {len(samples)} trials -> {samples_path}")
    n_chk = side_checks["match"] + side_checks["mismatch"]
    if n_chk and side_checks["mismatch"] / n_chk > 0.5:
        print(
            f"WARNING: in {100 * side_checks['mismatch'] / n_chk:.0f}% of frames, MediaPipe labeled the hand as the opposite side "
            f"from the selected one. The data is saved according to the selection, but set swap_handedness={not swap_handedness}."
        )
    return session_dir
