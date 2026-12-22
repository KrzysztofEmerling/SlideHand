"""Cross-validation, final training, and CV result persistence for multimodal models."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import GroupKFold, StratifiedKFold

from ..core.config import PROCESSED_DIR
from .dataset import MultimodalRecord, rows
from .models import ARCHITECTURES, ARCHITECTURE_LABELS, MultimodalGestureModel


def cv_splits(
    records: list[MultimodalRecord], n_splits: int = 5, seed: int = 0
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Session-based GroupKFold when >= 3 sessions exist; otherwise stratified random splits.

    Indices refer to the original `records` list (never augmented rows).
    """
    labels = np.array([r.label for r in records])
    groups = np.array([r.session for r in records])
    n_sessions = len(set(groups))
    if n_sessions >= 3:
        k = min(n_splits, n_sessions)
        cv = GroupKFold(n_splits=k)
        return (
            list(cv.split(records, labels, groups)),
            f"by session ({cv.n_splits} folds, test = unseen session)",
        )
    min_count = Counter(labels).most_common()[-1][1]
    k = max(2, min(n_splits, min_count))
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return (
        list(cv.split(records, labels)),
        f"random stratified, {k} folds (fewer than 3 sessions - optimistic result)",
    )


@dataclass
class CVResult:
    """Out-of-fold predictions and diagnostics for a single multimodal architecture."""

    arch: str
    classes: list[str]
    fold_acc: list[float] = field(default_factory=list)
    fold_f1: list[float] = field(default_factory=list)
    fold_loss: list[float] = field(default_factory=list)
    y_true: list[str] = field(default_factory=list)
    y_pred: list[str] = field(default_factory=list)
    y_proba: list[np.ndarray] = field(default_factory=list)
    index: list[int] = field(default_factory=list)
    sessions: list[str] = field(default_factory=list)
    histories: list[dict] = field(default_factory=list)
    train_sec: float = 0.0
    inference_ms_per_sample: float = 0.0
    n_params: int = 0

    @property
    def arch_label(self) -> str:
        return ARCHITECTURE_LABELS.get(self.arch, self.arch)

    @property
    def acc(self) -> float:
        return float(np.mean(self.fold_acc)) if self.fold_acc else 0.0

    @property
    def acc_std(self) -> float:
        return float(np.std(self.fold_acc)) if self.fold_acc else 0.0

    @property
    def macro_f1(self) -> float:
        return float(np.mean(self.fold_f1)) if self.fold_f1 else 0.0

    @property
    def proba_array(self) -> np.ndarray:
        if not self.y_proba:
            return np.zeros((0, len(self.classes)), dtype=np.float32)
        return np.stack(self.y_proba).astype(np.float32)


def _measure_inference_ms(
    model: MultimodalGestureModel, X_sensor: np.ndarray, X_video: np.ndarray
) -> float:
    """Measure average inference latency in ms/sample (after 1 warmup call)."""
    if len(X_sensor) == 0:
        return 0.0
    # Warmup (compiles JAX graph once)
    _ = model.predict_proba(X_sensor[:1], X_video[:1])
    t0 = time.perf_counter()
    _ = model.predict_proba(X_sensor, X_video)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return float(elapsed_ms / len(X_sensor))


def cross_validate(
    ds: dict,
    splits: list[tuple[np.ndarray, np.ndarray]],
    arch: str,
    classes: list[str],
    seed: int = 0,
    epochs: int = 120,
    batch_size: int = 32,
    patience: int = 15,
    val_frac: float = 0.15,
    model_kwargs: dict | None = None,
    verbose: bool = False,
) -> CVResult:
    """Cross-validate one architecture; augmented copies are strictly isolated to training."""
    res = CVResult(arch=arch, classes=list(classes))
    infer_times: list[float] = []
    label_order = list(classes)

    for k, (tr, te) in enumerate(splits):
        Xs_tr, Xv_tr, y_tr = rows(ds, tr, train=True)
        Xs_te, Xv_te, y_te = rows(ds, te, train=False)
        te_sorted = np.sort(te)
        m_te = np.isin(ds["source"], te_sorted) & ~ds["augmented"]
        sess_te = ds["session"][m_te].tolist()
        idx_te = ds["source"][m_te].tolist()

        t0 = time.perf_counter()
        model, hist = MultimodalGestureModel.train(
            arch,
            Xs_tr,
            Xv_tr,
            y_tr,
            classes=label_order,
            seed=seed + k,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            val_frac=val_frac,
            verbose=0,
            model_kwargs=model_kwargs,
        )
        res.train_sec += time.perf_counter() - t0
        res.n_params = model.n_params
        res.histories.append(hist)

        proba = model.predict_proba(Xs_te, Xv_te)
        proba = np.clip(proba, 1e-7, 1.0)
        proba /= proba.sum(axis=1, keepdims=True)
        pred = np.array(label_order)[proba.argmax(axis=1)]
        infer_times.append(_measure_inference_ms(model, Xs_te, Xv_te))

        res.fold_acc.append(float(accuracy_score(y_te, pred)))
        res.fold_f1.append(float(f1_score(y_te, pred, labels=label_order, average="macro", zero_division=0)))
        res.fold_loss.append(float(log_loss(y_te, proba, labels=label_order)))
        res.y_true.extend(y_te.tolist())
        res.y_pred.extend(pred.tolist())
        res.y_proba.extend(list(proba))
        res.index.extend(int(i) for i in idx_te)
        res.sessions.extend(sess_te)

        if verbose:
            print(
                f"  [{arch}] fold {k + 1}/{len(splits)}: "
                f"acc={res.fold_acc[-1]:.3f}, macro-F1={res.fold_f1[-1]:.3f}, loss={res.fold_loss[-1]:.3f}"
            )

    res.inference_ms_per_sample = float(np.mean(infer_times)) if infer_times else 0.0
    return res


def compare_cross_validate(
    ds: dict,
    splits: list[tuple[np.ndarray, np.ndarray]],
    classes: list[str],
    archs: tuple[str, ...] = ARCHITECTURES,
    seed: int = 0,
    epochs: int = 120,
    batch_size: int = 32,
    patience: int = 15,
    val_frac: float = 0.15,
    model_kwargs_map: dict[str, dict] | None = None,
    verbose: bool = True,
) -> dict[str, CVResult]:
    """Run cross-validation for both Variant A and Variant B on the exact same splits."""
    results: dict[str, CVResult] = {}
    kw_map = model_kwargs_map or {}
    for arch in archs:
        if verbose:
            print(f"\n=== Cross-validating {ARCHITECTURE_LABELS.get(arch, arch)} ===")
        results[arch] = cross_validate(
            ds,
            splits,
            arch=arch,
            classes=classes,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            val_frac=val_frac,
            model_kwargs=kw_map.get(arch),
            verbose=verbose,
        )
        if verbose:
            r = results[arch]
            print(
                f"  -> mean acc={r.acc:.3f} (±{r.acc_std:.3f}), "
                f"macro-F1={r.macro_f1:.3f}, params={r.n_params:,}, time={r.train_sec:.1f}s"
            )
    return results


def train_final(
    ds: dict,
    arch: str,
    classes: list[str],
    seed: int = 0,
    epochs: int = 120,
    batch_size: int = 32,
    patience: int = 15,
    val_frac: float = 0.15,
    model_kwargs: dict | None = None,
    verbose: int = 0,
) -> tuple[MultimodalGestureModel, dict]:
    """Train final model on all available samples (excluding low-confidence rows)."""
    Xs, Xv, y = rows(ds, np.unique(ds["source"]), train=True)
    return MultimodalGestureModel.train(
        arch,
        Xs,
        Xv,
        y,
        classes=classes,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        val_frac=val_frac,
        verbose=verbose,
        model_kwargs=model_kwargs,
    )


def save_cv_results(
    results: dict[str, CVResult],
    name: str,
    extra_meta: dict | None = None,
) -> Path:
    """Persist CV results to `data/processed/<name>_cv.npz` + `.json` for later evaluation."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = PROCESSED_DIR / f"{name}_cv.npz"
    json_path = PROCESSED_DIR / f"{name}_cv.json"

    arrays: dict[str, np.ndarray] = {}
    meta: dict = {"archs": list(results.keys()), "results": {}, **(extra_meta or {})}

    for arch, r in results.items():
        arrays[f"{arch}__y_true"] = np.array(r.y_true)
        arrays[f"{arch}__y_pred"] = np.array(r.y_pred)
        arrays[f"{arch}__y_proba"] = r.proba_array
        arrays[f"{arch}__index"] = np.array(r.index, dtype=np.int64)
        arrays[f"{arch}__sessions"] = np.array(r.sessions)
        meta["results"][arch] = {
            "classes": r.classes,
            "fold_acc": r.fold_acc,
            "fold_f1": r.fold_f1,
            "fold_loss": r.fold_loss,
            "histories": r.histories,
            "train_sec": r.train_sec,
            "inference_ms_per_sample": r.inference_ms_per_sample,
            "n_params": r.n_params,
        }

    np.savez_compressed(npz_path, **arrays)
    json_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return json_path


def load_cv_results(name: str) -> tuple[dict[str, CVResult], dict]:
    """Load persisted CV results from `data/processed/<name>_cv.{npz,json}`."""
    npz_path = PROCESSED_DIR / f"{name}_cv.npz"
    json_path = PROCESSED_DIR / f"{name}_cv.json"
    if not npz_path.exists() or not json_path.exists():
        raise FileNotFoundError(
            f"Saved CV results not found for '{name}' in {PROCESSED_DIR}. "
            "Run 8_multimodal_training.ipynb first."
        )
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    d = np.load(npz_path, allow_pickle=False)
    results: dict[str, CVResult] = {}
    for arch in meta["archs"]:
        m = meta["results"][arch]
        proba = d[f"{arch}__y_proba"]
        results[arch] = CVResult(
            arch=arch,
            classes=list(m["classes"]),
            fold_acc=list(m["fold_acc"]),
            fold_f1=list(m["fold_f1"]),
            fold_loss=list(m["fold_loss"]),
            y_true=d[f"{arch}__y_true"].tolist(),
            y_pred=d[f"{arch}__y_pred"].tolist(),
            y_proba=[proba[i] for i in range(len(proba))],
            index=d[f"{arch}__index"].tolist(),
            sessions=d[f"{arch}__sessions"].tolist(),
            histories=list(m.get("histories", [])),
            train_sec=float(m["train_sec"]),
            inference_ms_per_sample=float(m["inference_ms_per_sample"]),
            n_params=int(m["n_params"]),
        )
    return results, meta
