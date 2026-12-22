"""Project paths, time-window parameters, and loading the gesture list."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = (
    Path(__file__).resolve().parents[2]
)  # slidehand/core/config.py -> katalog projektu

CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # raw landmark recordings (one directory per session)
PROCESSED_DIR = DATA_DIR / "processed"  # features ready for training
SENSOR_DIR = DATA_DIR / "sensor"  # device sessions (ESP32-S3) labeled by the camera
MODELS_DIR = ROOT / "models"
MEDIAPIPE_DIR = MODELS_DIR / "mediapipe"  # MediaPipe hand_landmarker.task model
GESTURE_MODELS_DIR = MODELS_DIR / "gestures"  # trained gesture classifiers
MULTIMODAL_MODELS_DIR = MODELS_DIR / "multimodal"  # ESP32-S3 + video models

GESTURES_FILE = CONFIG_DIR / "gestures.json"
HAND_LANDMARKER_PATH = MEDIAPIPE_DIR / "hand_landmarker.task"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_MODEL_NAME = "gestures"  # models/gestures/<name>.keras

# --- A sample = SEQ_FRAMES consecutive frames with a detected hand (default value during recording;
# --- the model remembers the length it was trained on, and the demo uses the same length).
# --- For feature extraction, the sequence is resampled to WINDOW_FRAMES frames.
SEQ_FRAMES = 45  # approx. 1.5 s at 30 FPS
WINDOW_FRAMES = 20
SENSOR_WINDOW_STEPS = 100  # ESP32-S3 stream resampled to fixed steps per gesture window

# Movement direction relative to the hand: True -> the left hand's trajectory is mirrored like its shape,
# so "toward the other hand" means the same for both hands (right: left, left: right).
# False -> direction is calculated on the screen (e.g. "left" means left for both hands).
MIRROR_LEFT_TRAJECTORY = True


@dataclass(frozen=True)
class Gesture:
    id: str
    name: str
    instruction: str
    color: tuple[int, int, int]  # BGR
    opposite: str | None = None  # gesture in the opposite direction (blocked during the opposite cooldown)


def load_gestures(path: Path = GESTURES_FILE) -> tuple[list[Gesture], str]:
    """Returns (gesture list, class ID for 'no gesture')."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    gestures = [
        Gesture(
            g["id"],
            g["name"],
            g.get("instruction", ""),
            tuple(g.get("color", [255, 255, 255])),
            g.get("opposite"),
        )
        for g in cfg["gestures"]
    ]
    return gestures, cfg.get("none_id", "none")


def ensure_dirs() -> None:
    for d in (
        RAW_DIR,
        PROCESSED_DIR,
        SENSOR_DIR,
        MEDIAPIPE_DIR,
        GESTURE_MODELS_DIR,
        MULTIMODAL_MODELS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


# --- Device (ESP32-S3) exposed on localhost over TCP ---
SENSOR_HOST = "127.0.0.1"
SENSOR_PORT = 5555
SENSOR_MARKER_SEC = 0.5  # marker in the recorded session stream every 0.5 s
SENSOR_WINDOW_READINGS = 200  # default window length for sensor training
