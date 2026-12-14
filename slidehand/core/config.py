"""Ścieżki projektu, parametry okna czasowego i wczytywanie listy gestów."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = (
    Path(__file__).resolve().parents[2]
)  # slidehand/core/config.py -> katalog projektu

CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # surowe nagrania landmarków (katalog na sesję)
PROCESSED_DIR = DATA_DIR / "processed"  # cechy gotowe do treningu
SENSOR_DIR = DATA_DIR / "sensor"  # sesje z urządzenia (ESP32-S3) etykietowane kamerą
MODELS_DIR = ROOT / "models"
MEDIAPIPE_DIR = MODELS_DIR / "mediapipe"  # model MediaPipe hand_landmarker.task
GESTURE_MODELS_DIR = MODELS_DIR / "gestures"  # wytrenowane klasyfikatory gestów

GESTURES_FILE = CONFIG_DIR / "gestures.json"
HAND_LANDMARKER_PATH = MEDIAPIPE_DIR / "hand_landmarker.task"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_MODEL_NAME = "gesty"  # models/gestures/<nazwa>.keras

# --- Próbka = SEQ_FRAMES kolejnych klatek z wykrytą ręką (domyślna wartość przy nagrywaniu;
# --- model zapamiętuje długość, na której był trenowany, i demo używa tej samej).
# --- Do cech sekwencja jest przepróbkowana do WINDOW_FRAMES klatek.
SEQ_FRAMES = 45  # ok. 1.5 s przy 30 FPS
WINDOW_FRAMES = 20

# Kierunek ruchu względem ręki: True -> trajektoria lewej ręki jest odbijana jak jej kształt,
# więc "w stronę drugiej ręki" znaczy to samo dla obu rąk (prawa: w lewo, lewa: w prawo).
# False -> kierunek liczony na ekranie (np. "w lewo" to w lewo dla obu rąk).
MIRROR_LEFT_TRAJECTORY = True


@dataclass(frozen=True)
class Gesture:
    id: str
    name: str
    instruction: str
    color: tuple[int, int, int]  # BGR


def load_gestures(path: Path = GESTURES_FILE) -> tuple[list[Gesture], str]:
    """Zwraca (lista gestów, id klasy 'brak gestu')."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    gestures = [
        Gesture(
            g["id"],
            g["name"],
            g.get("instruction", ""),
            tuple(g.get("color", [255, 255, 255])),
        )
        for g in cfg["gestures"]
    ]
    return gestures, cfg.get("none_id", "none")


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, SENSOR_DIR, MEDIAPIPE_DIR, GESTURE_MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --- Urządzenie (ESP32-S3) wystawione na localhoście przez TCP ---
SENSOR_HOST = "127.0.0.1"
SENSOR_PORT = 5555
