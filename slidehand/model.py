"""Keras gesture classifier, saved to models/gestures/<name>.keras.

A <name>.json file containing metadata (classes, sample length, recording FPS,
validation score, etc.) is saved alongside the .keras file.
Feature normalization is a model layer, so the .keras file is self-contained.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
import keras  # noqa: E402
import numpy as np  # noqa: E402

from .config import GESTURE_MODELS_DIR  # noqa: E402


def model_path(name: str | Path) -> Path:
    """Model name (e.g. "gestures") -> models/gestures/gestures.keras; paths remain unchanged."""
    p = Path(name)
    return p if p.suffix == ".keras" else GESTURE_MODELS_DIR / f"{name}.keras"


def list_models() -> list[str]:
    return sorted(p.stem for p in GESTURE_MODELS_DIR.glob("*.keras"))


def build_net(X: np.ndarray, n_classes: int) -> keras.Model:
    norm = keras.layers.Normalization()
    norm.adapt(X)
    net = keras.Sequential(
        [
            keras.Input((X.shape[1],)),
            norm,
            keras.layers.Dense(256, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(n_classes, activation="softmax"),
        ]
    )
    net.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return net


class GestureModel:
    def __init__(self, net: keras.Model, classes: list[str], meta: dict | None = None):
        self.net = net
        self.classes = list(classes)
        self.meta = dict(meta or {})

    @classmethod
    def train(
        cls,
        X,
        y,
        classes=None,
        seed=0,
        epochs=200,
        batch_size=64,
        patience=15,
        val_frac=0.1,
        verbose=0,
    ) -> GestureModel:
        """Train with early stopping on a random `val_frac` of the training data."""
        keras.utils.set_random_seed(seed)
        classes = list(classes) if classes is not None else sorted(set(y))
        idx = {c: i for i, c in enumerate(classes)}
        order = np.random.default_rng(seed).permutation(len(y))
        X, yi = (
            np.asarray(X, np.float32)[order],
            np.array([idx[c] for c in y], np.int32)[order],
        )
        net = build_net(X, len(classes))
        net.fit(
            X,
            yi,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=val_frac,
            verbose=verbose,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    patience=patience, restore_best_weights=True
                )
            ],
        )
        return cls(net, classes)

    def predict_proba(self, X) -> np.ndarray:
        return np.asarray(self.net.predict_on_batch(np.asarray(X, np.float32)))

    def predict(self, X) -> np.ndarray:
        return np.array(self.classes)[self.predict_proba(X).argmax(1)]

    def save(self, name: str | Path) -> Path:
        path = model_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.net.save(path)
        meta = {**self.meta, "classes": self.classes}
        path.with_suffix(".json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, name: str | Path) -> GestureModel:
        path = model_path(name)
        if not path.exists():
            raise FileNotFoundError(f"Model not found at {path}. Available: {list_models()}")
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return cls(keras.models.load_model(path), meta["classes"], meta)
