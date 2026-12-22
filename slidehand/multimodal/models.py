"""Multimodal gesture classification models (ESP32-S3 + video landmarks) in Keras 3 (JAX).

Both architectures share the exact same two inputs:
    - `sensor`: (batch, T_sensor, C)       resampled ESP32-S3 time series
    - `video`:  (batch, T_video, F_video)  per-frame hand shape + trajectory features
And produce the exact same output:
    - `probs`:  (batch, n_classes)         softmax class probabilities

Architectures:
    - Variant A (`cnn_mlp`):       Dual-branch 1D-CNN encoder + MLP fusion head
    - Variant B (`cnn_gru_proto`): Dual-branch 1D-CNN + GRU encoder + learnable prototype head
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
import keras
import numpy as np
from keras import ops

from ..core.config import MULTIMODAL_MODELS_DIR

ARCHITECTURES = ("cnn_mlp", "cnn_gru_proto")
ARCHITECTURE_LABELS = {
    "cnn_mlp": "Variant A: 1D-CNN + MLP",
    "cnn_gru_proto": "Variant B: CNN + GRU + Prototypes",
}


def multimodal_model_path(name: str | Path) -> Path:
    """Model name (e.g. 'variant_a_cnn_mlp') -> models/multimodal/<name>.keras."""
    p = Path(name)
    return p if p.suffix == ".keras" else MULTIMODAL_MODELS_DIR / f"{name}.keras"


def list_multimodal_models() -> list[str]:
    if not MULTIMODAL_MODELS_DIR.exists():
        return []
    return sorted(p.stem for p in MULTIMODAL_MODELS_DIR.glob("*.keras"))


@keras.saving.register_keras_serializable(package="slidehand")
class L2Normalize(keras.layers.Layer):
    """Row-wise L2 normalization (serializable across Keras 3 backends)."""

    def __init__(self, epsilon: float = 1e-6, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = float(epsilon)

    def call(self, inputs):
        norm = ops.sqrt(ops.sum(ops.square(inputs), axis=-1, keepdims=True) + self.epsilon)
        return inputs / norm

    def get_config(self) -> dict:
        return {**super().get_config(), "epsilon": self.epsilon}


@keras.saving.register_keras_serializable(package="slidehand")
class PrototypeLayer(keras.layers.Layer):
    """Cosine-similarity learnable prototype classification head.

    Maintains `n_classes * n_prototypes_per_class` unit-norm prototypes in embedding space.
    For each class, aggregates prototype similarities using smooth log-sum-exp pooling
    (soft nearest-prototype) and adds a small intra-class diversity regularizer so
    multiple prototypes per class do not collapse onto a single vector.
    """

    def __init__(
        self,
        n_classes: int,
        n_prototypes_per_class: int = 3,
        init_scale: float = 8.0,
        diversity_weight: float = 0.05,
        epsilon: float = 1e-6,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.n_classes = int(n_classes)
        self.n_prototypes_per_class = int(n_prototypes_per_class)
        self.init_scale = float(init_scale)
        self.diversity_weight = float(diversity_weight)
        self.epsilon = float(epsilon)

    def build(self, input_shape):
        dim = int(input_shape[-1])
        n_proto = self.n_classes * self.n_prototypes_per_class
        self.prototypes = self.add_weight(
            name="prototypes",
            shape=(n_proto, dim),
            initializer=keras.initializers.Orthogonal(seed=0)
            if n_proto <= dim
            else keras.initializers.RandomNormal(stddev=0.1, seed=0),
            trainable=True,
        )
        # Learnable positive temperature stored in log-space (softplus inverse approximation)
        init_raw = float(np.log(np.expm1(max(self.init_scale, 1e-3))))
        self.raw_scale = self.add_weight(
            name="raw_scale",
            shape=(),
            initializer=keras.initializers.Constant(init_raw),
            trainable=True,
        )
        super().build(input_shape)

    def _normalized_prototypes(self):
        norm = ops.sqrt(
            ops.sum(ops.square(self.prototypes), axis=-1, keepdims=True) + self.epsilon
        )
        return self.prototypes / norm

    def _scale(self):
        return ops.clip(ops.softplus(self.raw_scale), 1.0, 30.0)

    def call(self, inputs):
        z_norm = inputs / ops.sqrt(
            ops.sum(ops.square(inputs), axis=-1, keepdims=True) + self.epsilon
        )
        p_norm = self._normalized_prototypes()  # (C*K, D)
        sims = ops.matmul(z_norm, ops.transpose(p_norm))  # (B, C*K)
        scaled = self._scale() * sims
        grouped = ops.reshape(
            scaled, (-1, self.n_classes, self.n_prototypes_per_class)
        )
        # Log-sum-exp pooling over K prototypes per class minus log(K)
        logits = ops.logsumexp(grouped, axis=-1) - float(
            np.log(max(self.n_prototypes_per_class, 1))
        )

        # Intra-class diversity regularizer: penalize duplicate prototypes in the same class
        if self.n_prototypes_per_class > 1 and self.diversity_weight > 0:
            p_grp = ops.reshape(
                p_norm, (self.n_classes, self.n_prototypes_per_class, -1)
            )
            gram = ops.einsum("ckd,cjd->ckj", p_grp, p_grp)
            eye = ops.eye(self.n_prototypes_per_class)[None, :, :]
            off_diag = (gram - eye) * (1.0 - eye)
            denom = self.n_classes * self.n_prototypes_per_class * (
                self.n_prototypes_per_class - 1
            )
            self.add_loss(self.diversity_weight * ops.sum(ops.square(off_diag)) / denom)

        return ops.softmax(logits, axis=-1)

    def get_config(self) -> dict:
        return {
            **super().get_config(),
            "n_classes": self.n_classes,
            "n_prototypes_per_class": self.n_prototypes_per_class,
            "init_scale": self.init_scale,
            "diversity_weight": self.diversity_weight,
            "epsilon": self.epsilon,
        }


def _make_norm_layer(name: str, data: np.ndarray | None) -> keras.layers.Normalization:
    norm = keras.layers.Normalization(axis=-1, name=name)
    if data is not None:
        norm.adapt(np.asarray(data, dtype=np.float32))
    return norm


def build_cnn_mlp(
    sensor_shape: tuple[int, int],
    video_shape: tuple[int, int],
    n_classes: int,
    X_sensor_train: np.ndarray | None = None,
    X_video_train: np.ndarray | None = None,
    dropout: float = 0.35,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Variant A: dual-branch 1D-CNN temporal encoders + MLP classification head."""
    sensor_in = keras.Input(shape=sensor_shape, name="sensor")
    video_in = keras.Input(shape=video_shape, name="video")

    # --- Sensor 1D-CNN branch ---
    s = _make_norm_layer("sensor_norm", X_sensor_train)(sensor_in)
    s = keras.layers.Conv1D(64, kernel_size=5, padding="same", name="s_conv1")(s)
    s = keras.layers.BatchNormalization(name="s_bn1")(s)
    s = keras.layers.Activation("relu", name="s_relu1")(s)
    s = keras.layers.SpatialDropout1D(0.15, name="s_drop1")(s)
    if sensor_shape[0] >= 8:
        s = keras.layers.MaxPooling1D(pool_size=2, name="s_pool1")(s)

    s = keras.layers.Conv1D(128, kernel_size=5, padding="same", name="s_conv2")(s)
    s = keras.layers.BatchNormalization(name="s_bn2")(s)
    s = keras.layers.Activation("relu", name="s_relu2")(s)
    if sensor_shape[0] >= 16:
        s = keras.layers.MaxPooling1D(pool_size=2, name="s_pool2")(s)

    s = keras.layers.Conv1D(128, kernel_size=3, padding="same", name="s_conv3")(s)
    s = keras.layers.BatchNormalization(name="s_bn3")(s)
    s = keras.layers.Activation("relu", name="s_relu3")(s)
    s_feat = keras.layers.Concatenate(name="s_pool_cat")(
        [
            keras.layers.GlobalAveragePooling1D(name="s_gap")(s),
            keras.layers.GlobalMaxPooling1D(name="s_gmp")(s),
        ]
    )
    s_feat = keras.layers.Dense(128, activation="relu", name="s_proj")(s_feat)

    # --- Video 1D-CNN branch ---
    v = _make_norm_layer("video_norm", X_video_train)(video_in)
    v = keras.layers.Conv1D(64, kernel_size=3, padding="same", name="v_conv1")(v)
    v = keras.layers.BatchNormalization(name="v_bn1")(v)
    v = keras.layers.Activation("relu", name="v_relu1")(v)
    v = keras.layers.SpatialDropout1D(0.15, name="v_drop1")(v)

    v = keras.layers.Conv1D(128, kernel_size=3, padding="same", name="v_conv2")(v)
    v = keras.layers.BatchNormalization(name="v_bn2")(v)
    v = keras.layers.Activation("relu", name="v_relu2")(v)
    v_feat = keras.layers.Concatenate(name="v_pool_cat")(
        [
            keras.layers.GlobalAveragePooling1D(name="v_gap")(v),
            keras.layers.GlobalMaxPooling1D(name="v_gmp")(v),
        ]
    )
    v_feat = keras.layers.Dense(128, activation="relu", name="v_proj")(v_feat)

    # --- Fusion + MLP head ---
    h = keras.layers.Concatenate(name="fusion")([s_feat, v_feat])
    h = keras.layers.Dense(128, activation="relu", name="mlp_fc1")(h)
    h = keras.layers.Dropout(dropout, name="mlp_drop1")(h)
    h = keras.layers.Dense(64, activation="relu", name="embedding")(h)
    h = keras.layers.Dropout(max(dropout - 0.1, 0.1), name="mlp_drop2")(h)
    probs = keras.layers.Dense(n_classes, activation="softmax", name="probs")(h)

    model = keras.Model(
        inputs={"sensor": sensor_in, "video": video_in},
        outputs=probs,
        name="variant_a_cnn_mlp",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn_gru_proto(
    sensor_shape: tuple[int, int],
    video_shape: tuple[int, int],
    n_classes: int,
    X_sensor_train: np.ndarray | None = None,
    X_video_train: np.ndarray | None = None,
    gru_units: int = 64,
    embedding_dim: int = 64,
    n_prototypes_per_class: int = 3,
    init_scale: float = 8.0,
    diversity_weight: float = 0.05,
    dropout: float = 0.25,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Variant B: dual-branch 1D-CNN + GRU spatio-temporal encoders + Prototype head."""
    sensor_in = keras.Input(shape=sensor_shape, name="sensor")
    video_in = keras.Input(shape=video_shape, name="video")

    # --- Sensor CNN + GRU branch ---
    s = _make_norm_layer("sensor_norm", X_sensor_train)(sensor_in)
    s = keras.layers.Conv1D(64, kernel_size=5, padding="same", name="s_conv1")(s)
    s = keras.layers.BatchNormalization(name="s_bn1")(s)
    s = keras.layers.Activation("relu", name="s_relu1")(s)
    if sensor_shape[0] >= 8:
        s = keras.layers.MaxPooling1D(pool_size=2, name="s_pool1")(s)
    s = keras.layers.SpatialDropout1D(0.15, name="s_drop1")(s)

    s = keras.layers.Conv1D(64, kernel_size=3, padding="same", name="s_conv2")(s)
    s = keras.layers.BatchNormalization(name="s_bn2")(s)
    s = keras.layers.Activation("relu", name="s_relu2")(s)
    if sensor_shape[0] >= 16:
        s = keras.layers.MaxPooling1D(pool_size=2, name="s_pool2")(s)
    s_feat = keras.layers.GRU(gru_units, dropout=0.2, name="s_gru")(s)

    # --- Video CNN + GRU branch ---
    v = _make_norm_layer("video_norm", X_video_train)(video_in)
    v = keras.layers.Conv1D(64, kernel_size=3, padding="same", name="v_conv1")(v)
    v = keras.layers.BatchNormalization(name="v_bn1")(v)
    v = keras.layers.Activation("relu", name="v_relu1")(v)
    v = keras.layers.SpatialDropout1D(0.15, name="v_drop1")(v)
    v_feat = keras.layers.GRU(gru_units, dropout=0.2, name="v_gru")(v)

    # --- Embedding fusion + Prototypes ---
    h = keras.layers.Concatenate(name="fusion")([s_feat, v_feat])
    h = keras.layers.Dropout(dropout, name="embed_drop")(h)
    h = keras.layers.Dense(embedding_dim, name="embed_proj")(h)
    h = keras.layers.BatchNormalization(name="embed_bn")(h)
    z = L2Normalize(name="embedding")(h)

    probs = PrototypeLayer(
        n_classes=n_classes,
        n_prototypes_per_class=n_prototypes_per_class,
        init_scale=init_scale,
        diversity_weight=diversity_weight,
        name="prototypes",
    )(z)

    model = keras.Model(
        inputs={"sensor": sensor_in, "video": video_in},
        outputs=probs,
        name="variant_b_cnn_gru_proto",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model(
    arch: str,
    sensor_shape: tuple[int, int],
    video_shape: tuple[int, int],
    n_classes: int,
    X_sensor_train: np.ndarray | None = None,
    X_video_train: np.ndarray | None = None,
    **kwargs,
) -> keras.Model:
    if arch == "cnn_mlp":
        return build_cnn_mlp(
            sensor_shape, video_shape, n_classes, X_sensor_train, X_video_train, **kwargs
        )
    if arch == "cnn_gru_proto":
        return build_cnn_gru_proto(
            sensor_shape, video_shape, n_classes, X_sensor_train, X_video_train, **kwargs
        )
    raise ValueError(f"Unknown architecture '{arch}'. Expected one of {ARCHITECTURES}.")


def _stratified_val_split(yi: np.ndarray, val_frac: float, rng: np.random.Generator):
    """Stratified train/val index split keeping at least 1 sample per class in train."""
    train_idx, val_idx = [], []
    for c in np.unique(yi):
        c_idx = np.flatnonzero(yi == c)
        rng.shuffle(c_idx)
        n_val = int(round(len(c_idx) * val_frac))
        if len(c_idx) >= 3:
            n_val = max(1, min(n_val, len(c_idx) - 1))
        else:
            n_val = 0
        val_idx.extend(c_idx[:n_val].tolist())
        train_idx.extend(c_idx[n_val:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return np.array(train_idx, dtype=np.int64), np.array(val_idx, dtype=np.int64)


class MultimodalGestureModel:
    """Self-contained wrapper around Variant A / Variant B Keras models."""

    def __init__(
        self,
        net: keras.Model,
        classes: list[str],
        arch: str,
        meta: dict | None = None,
    ):
        self.net = net
        self.classes = list(classes)
        self.arch = arch
        self.meta = dict(meta or {})

    @property
    def n_params(self) -> int:
        return int(self.net.count_params())

    @classmethod
    def train(
        cls,
        arch: str,
        X_sensor: np.ndarray,
        X_video: np.ndarray,
        y,
        classes: list[str] | None = None,
        seed: int = 0,
        epochs: int = 120,
        batch_size: int = 32,
        patience: int = 15,
        val_frac: float = 0.15,
        val_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        verbose: int = 0,
        model_kwargs: dict | None = None,
    ) -> tuple[MultimodalGestureModel, dict]:
        """Train with early stopping and LR scheduling.

        Normalization layers are adapted strictly on the training split (never on val/test).
        Returns `(model, history_dict)`.
        """
        keras.utils.set_random_seed(seed)
        rng = np.random.default_rng(seed)
        classes = list(classes) if classes is not None else sorted(set(y))
        cls_to_idx = {c: i for i, c in enumerate(classes)}

        Xs = np.asarray(X_sensor, dtype=np.float32)
        Xv = np.asarray(X_video, dtype=np.float32)
        yi = np.array([cls_to_idx[c] for c in y], dtype=np.int32)

        if val_data is not None:
            Xs_tr, Xv_tr, y_tr = Xs, Xv, yi
            Xs_va = np.asarray(val_data[0], dtype=np.float32)
            Xv_va = np.asarray(val_data[1], dtype=np.float32)
            y_va = np.array([cls_to_idx[c] for c in val_data[2]], dtype=np.int32)
        else:
            tr_i, va_i = _stratified_val_split(yi, val_frac, rng)
            Xs_tr, Xv_tr, y_tr = Xs[tr_i], Xv[tr_i], yi[tr_i]
            if len(va_i) > 0:
                Xs_va, Xv_va, y_va = Xs[va_i], Xv[va_i], yi[va_i]
            else:
                Xs_va = Xv_va = y_va = None

        net = build_model(
            arch,
            sensor_shape=Xs_tr.shape[1:],
            video_shape=Xv_tr.shape[1:],
            n_classes=len(classes),
            X_sensor_train=Xs_tr,
            X_video_train=Xv_tr,
            **(model_kwargs or {}),
        )

        callbacks = []
        monitor = "val_loss" if y_va is not None else "loss"
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor=monitor, patience=patience, restore_best_weights=True
            )
        )
        callbacks.append(
            keras.callbacks.ReduceLROnPlateau(
                monitor=monitor, factor=0.5, patience=max(5, patience // 3), min_lr=1e-5
            )
        )

        fit_kw = dict(
            epochs=epochs,
            batch_size=min(batch_size, max(1, len(y_tr))),
            verbose=verbose,
            callbacks=callbacks,
        )
        if y_va is not None:
            fit_kw["validation_data"] = ({"sensor": Xs_va, "video": Xv_va}, y_va)

        hist = net.fit({"sensor": Xs_tr, "video": Xv_tr}, y_tr, **fit_kw)
        history = {k: [float(x) for x in v] for k, v in hist.history.items()}
        meta = {
            "arch": arch,
            "arch_label": ARCHITECTURE_LABELS.get(arch, arch),
            "sensor_shape": list(Xs_tr.shape[1:]),
            "video_shape": list(Xv_tr.shape[1:]),
            "n_params": int(net.count_params()),
            "model_kwargs": model_kwargs or {},
        }
        return cls(net, classes, arch, meta), history

    def predict_proba(self, X_sensor: np.ndarray, X_video: np.ndarray) -> np.ndarray:
        out = self.net.predict(
            {
                "sensor": np.asarray(X_sensor, dtype=np.float32),
                "video": np.asarray(X_video, dtype=np.float32),
            },
            verbose=0,
        )
        return np.asarray(out, dtype=np.float32)

    def predict(self, X_sensor: np.ndarray, X_video: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X_sensor, X_video)
        return np.array(self.classes)[proba.argmax(axis=1)]

    def save(self, name: str | Path) -> Path:
        path = multimodal_model_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.net.save(path)
        meta = {
            **self.meta,
            "arch": self.arch,
            "classes": self.classes,
            "n_params": self.n_params,
            "file_size_bytes": path.stat().st_size,
        }
        path.with_suffix(".json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, name: str | Path) -> MultimodalGestureModel:
        path = multimodal_model_path(name)
        if not path.exists():
            raise FileNotFoundError(
                f"Multimodal model not found at {path}. Available: {list_multimodal_models()}"
            )
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        net = keras.models.load_model(path)
        return cls(net, meta["classes"], meta.get("arch", "unknown"), meta)


def extract_prototype_analysis(
    model: MultimodalGestureModel,
    X_sensor: np.ndarray,
    X_video: np.ndarray,
) -> dict:
    """Extract normalized embeddings and learned prototype geometry for Variant B.

    Returns dict with keys:
        embeddings:      (N, D) float32 unit-norm sample embeddings
        prototypes:      (C*K, D) float32 unit-norm prototype vectors
        proto_classes:   (C*K,) str class label for each prototype
        scale:           float learned cosine temperature
        distances:       (N, C*K) float32 Euclidean distance to each prototype
        nearest_proto:   (N,) int index of closest prototype
        nearest_dist:    (N,) float32 distance to closest prototype
    """
    try:
        proto_layer = model.net.get_layer("prototypes")
        embed_layer = model.net.get_layer("embedding")
    except ValueError as e:
        raise ValueError(
            f"Model '{model.arch}' does not contain PrototypeLayer / embedding layer."
        ) from e

    extractor = keras.Model(inputs=model.net.inputs, outputs=embed_layer.output)
    emb = np.asarray(
        extractor.predict(
            {
                "sensor": np.asarray(X_sensor, dtype=np.float32),
                "video": np.asarray(X_video, dtype=np.float32),
            },
            verbose=0,
        ),
        dtype=np.float32,
    )
    emb /= np.maximum(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-6)

    raw_p = np.asarray(proto_layer.prototypes.numpy(), dtype=np.float32)
    protos = raw_p / np.maximum(np.linalg.norm(raw_p, axis=-1, keepdims=True), 1e-6)
    k = proto_layer.n_prototypes_per_class
    proto_classes = np.array([c for c in model.classes for _ in range(k)])
    raw_scale = float(proto_layer.raw_scale.numpy())
    scale = float(np.clip(np.log1p(np.exp(raw_scale)), 1.0, 30.0))

    # Euclidean distances on unit hypersphere: sqrt(max(2 - 2*cos, 0))
    cos = emb @ protos.T
    dists = np.sqrt(np.maximum(2.0 - 2.0 * cos, 0.0)).astype(np.float32)
    nearest_proto = dists.argmin(axis=1)
    nearest_dist = dists[np.arange(len(emb)), nearest_proto]

    return {
        "embeddings": emb,
        "prototypes": protos,
        "proto_classes": proto_classes,
        "scale": scale,
        "distances": dists,
        "nearest_proto": nearest_proto,
        "nearest_dist": nearest_dist,
    }
