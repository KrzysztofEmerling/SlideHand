"""Multimodal (ESP32-S3 + video landmarks) training, modeling, and evaluation pipeline.

Supports two architectures on the exact same paired input `(sensor, video)`:
  - Variant A (`cnn_mlp`):       1D-CNN + MLP
  - Variant B (`cnn_gru_proto`): CNN + GRU + Prototypes
"""

from .dataset import (
    MultimodalAugConfig,
    MultimodalRecord,
    build_multimodal_dataset,
    data_status,
    describe,
    load_multimodal_dataset,
    load_multimodal_records,
    make_synthetic_records,
    resample_sensor_window,
    save_multimodal_dataset,
)
from .models import (
    ARCHITECTURES,
    ARCHITECTURE_LABELS,
    MultimodalGestureModel,
    PrototypeLayer,
    build_cnn_gru_proto,
    build_cnn_mlp,
    build_model,
    extract_prototype_analysis,
    list_multimodal_models,
)

__all__ = [
    "ARCHITECTURES",
    "ARCHITECTURE_LABELS",
    "MultimodalAugConfig",
    "MultimodalGestureModel",
    "MultimodalRecord",
    "PrototypeLayer",
    "build_cnn_gru_proto",
    "build_cnn_mlp",
    "build_model",
    "build_multimodal_dataset",
    "data_status",
    "describe",
    "extract_prototype_analysis",
    "list_multimodal_models",
    "load_multimodal_dataset",
    "load_multimodal_records",
    "make_synthetic_records",
    "resample_sensor_window",
    "save_multimodal_dataset",
]
