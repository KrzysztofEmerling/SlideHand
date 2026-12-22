"""Post-training evaluation and head-to-head comparison of Variant A vs Variant B."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    log_loss,
)

from ..core.config import PROCESSED_DIR
from .models import ARCHITECTURE_LABELS
from .training import CVResult


def expected_calibration_error(
    y_true: list[str] | np.ndarray,
    y_proba: np.ndarray,
    classes: list[str],
    n_bins: int = 10,
) -> float:
    """Compute top-label Expected Calibration Error (ECE)."""
    if len(y_true) == 0:
        return 0.0
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    yi = np.array([cls_to_idx[c] for c in y_true], dtype=np.int64)
    conf = y_proba.max(axis=1)
    pred = y_proba.argmax(axis=1)
    correct = (pred == yi).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += (mask.mean()) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def none_false_positive_rate(
    y_true: list[str] | np.ndarray,
    y_pred: list[str] | np.ndarray,
    none_id: str = "none",
) -> float | None:
    """Fraction of `none` samples falsely predicted as a gesture (lower is better)."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    mask = yt == none_id
    if not mask.any():
        return None
    return float((yp[mask] != none_id).mean())


def _align_by_index(res_a: CVResult, res_b: CVResult):
    """Align two CVResults strictly by original record index for paired testing."""
    map_a = {idx: (t, p) for idx, t, p in zip(res_a.index, res_a.y_true, res_a.y_pred)}
    map_b = {idx: (t, p) for idx, t, p in zip(res_b.index, res_b.y_true, res_b.y_pred)}
    common = sorted(set(map_a) & set(map_b))
    yt = np.array([map_a[i][0] for i in common])
    pa = np.array([map_a[i][1] for i in common])
    pb = np.array([map_b[i][1] for i in common])
    return yt, pa, pb


def mcnemar_test(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> dict:
    """Paired McNemar test comparing two classifiers on identical samples.

    Uses exact two-sided binomial test on discordant pairs (safe for small datasets).
    """
    ca = pred_a == y_true
    cb = pred_b == y_true
    n10 = int(np.sum(ca & ~cb))  # A correct, B wrong
    n01 = int(np.sum(~ca & cb))  # B correct, A wrong
    n = n10 + n01
    if n == 0:
        return {"a_only_correct": 0, "b_only_correct": 0, "p_value": 1.0, "significant_05": False}

    # Exact two-sided binomial p-value with p=0.5
    k = min(n10, n01)
    tail = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    p_val = float(min(1.0, 2.0 * tail))
    return {
        "a_only_correct": n10,
        "b_only_correct": n01,
        "p_value": p_val,
        "significant_05": bool(p_val < 0.05),
    }


def evaluate_result(res: CVResult, none_id: str = "none") -> dict:
    """Compute comprehensive OOF evaluation metrics for one CVResult."""
    proba = res.proba_array
    classes = res.classes
    yt, yp = res.y_true, res.y_pred
    report = classification_report(
        yt, yp, labels=classes, output_dict=True, zero_division=0
    )
    return {
        "arch": res.arch,
        "arch_label": res.arch_label,
        "n_samples": len(yt),
        "accuracy": float(accuracy_score(yt, yp)),
        "fold_acc_mean": res.acc,
        "fold_acc_std": res.acc_std,
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, labels=classes, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(yt, yp, labels=classes, average="weighted", zero_division=0)),
        "log_loss": float(log_loss(yt, np.clip(proba, 1e-7, 1.0), labels=classes)),
        "ece": expected_calibration_error(yt, proba, classes),
        "none_fpr": none_false_positive_rate(yt, yp, none_id=none_id),
        "n_params": res.n_params,
        "train_sec": res.train_sec,
        "inference_ms_per_sample": res.inference_ms_per_sample,
        "per_class": {
            c: {
                "precision": float(report[c]["precision"]),
                "recall": float(report[c]["recall"]),
                "f1": float(report[c]["f1-score"]),
                "support": int(report[c]["support"]),
            }
            for c in classes
        },
    }


def compare_results(
    results: dict[str, CVResult],
    none_id: str = "none",
    model_sizes_bytes: dict[str, int] | None = None,
) -> dict:
    """Compare all CVResults and produce a clear recommendation."""
    metrics: dict[str, dict] = {}
    for arch, res in results.items():
        m = evaluate_result(res, none_id=none_id)
        if model_sizes_bytes and arch in model_sizes_bytes:
            m["model_size_kb"] = round(model_sizes_bytes[arch] / 1024.0, 1)
        metrics[arch] = m

    archs = list(results.keys())
    pairwise: dict[str, dict] = {}
    if len(archs) == 2:
        a, b = archs
        yt, pa, pb = _align_by_index(results[a], results[b])
        pairwise[f"{a}_vs_{b}"] = mcnemar_test(yt, pa, pb)

    # Ranking: primary Macro-F1, secondary lower none_fpr, tertiary lower log_loss
    def rank_key(arch: str):
        m = metrics[arch]
        fpr = m["none_fpr"] if m["none_fpr"] is not None else 0.0
        return (round(m["macro_f1"], 4), -round(fpr, 4), -round(m["log_loss"], 4))

    ranked = sorted(archs, key=rank_key, reverse=True)
    winner = ranked[0]
    reason = f"Highest Macro-F1 ({metrics[winner]['macro_f1']:.3f})"
    if len(ranked) >= 2:
        runner = ranked[1]
        diff_f1 = metrics[winner]["macro_f1"] - metrics[runner]["macro_f1"]
        pair_key = f"{archs[0]}_vs_{archs[1]}"
        mc = pairwise.get(pair_key, {})
        if abs(diff_f1) < 0.01:
            reason = (
                f"Tie within 0.01 Macro-F1 (delta={diff_f1:+.3f}); tie-broken by "
                f"lower none-FPR / log-loss"
            )
        if mc:
            reason += f"; McNemar p={mc['p_value']:.4f}"
            if not mc["significant_05"]:
                reason += " (not statistically significant at α=0.05)"

    return {
        "metrics": metrics,
        "pairwise_mcnemar": pairwise,
        "ranking": ranked,
        "winner": winner,
        "winner_label": ARCHITECTURE_LABELS.get(winner, winner),
        "reason": reason,
    }


def format_comparison_table(comparison: dict) -> str:
    """Format a readable plain-text summary table comparing Variant A and Variant B."""
    lines = []
    header = (
        f"{'Architecture':34s} {'Acc':>7s} {'BalAcc':>7s} {'MacF1':>7s} "
        f"{'LogLoss':>8s} {'ECE':>7s} {'NoneFPR':>8s} {'Params':>9s} {'ms/smp':>7s}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for arch in comparison["ranking"]:
        m = comparison["metrics"][arch]
        fpr = f"{m['none_fpr']:.3f}" if m["none_fpr"] is not None else "  n/a"
        lines.append(
            f"{m['arch_label']:34s} {m['accuracy']:7.3f} {m['balanced_accuracy']:7.3f} "
            f"{m['macro_f1']:7.3f} {m['log_loss']:8.3f} {m['ece']:7.3f} {fpr:>8s} "
            f"{m['n_params']:9,d} {m['inference_ms_per_sample']:7.2f}"
        )
    lines.append("")
    lines.append(f"Recommended: {comparison['winner_label']}")
    lines.append(f"Reason:      {comparison['reason']}")
    return "\n".join(lines)


def plot_confusion_matrices(
    results: dict[str, CVResult], normalize: str | None = "true"
):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.4), squeeze=False)
    for ax, (arch, res) in zip(axes[0], results.items()):
        ConfusionMatrixDisplay.from_predictions(
            res.y_true,
            res.y_pred,
            labels=res.classes,
            normalize=normalize,
            values_format=".2f" if normalize else "d",
            colorbar=False,
            xticks_rotation=25,
            ax=ax,
        )
        ax.set_title(f"{res.arch_label}\nacc={res.acc:.3f} | macro-F1={res.macro_f1:.3f}")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    plt.tight_layout()
    return fig


def plot_per_class_f1(results: dict[str, CVResult]):
    archs = list(results.keys())
    classes = results[archs[0]].classes
    x = np.arange(len(classes))
    w = 0.72 / max(len(archs), 1)
    fig, ax = plt.subplots(figsize=(max(6.5, 2.2 * len(classes)), 4.2))
    for i, arch in enumerate(archs):
        res = results[arch]
        scores = [
            f1_score(
                np.array(res.y_true) == c,
                np.array(res.y_pred) == c,
                zero_division=0,
            )
            for c in classes
        ]
        offset = (i - (len(archs) - 1) / 2.0) * w
        bars = ax.bar(x + offset, scores, width=w, label=res.arch_label)
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.015,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1-score")
    ax.set_title("Per-class F1-score (out-of-fold)")
    ax.legend(frameon=False)
    plt.tight_layout()
    return fig


def plot_per_session_accuracy(results: dict[str, CVResult]):
    archs = list(results.keys())
    sessions = sorted(set(results[archs[0]].sessions))
    x = np.arange(len(sessions))
    w = 0.72 / max(len(archs), 1)
    fig, ax = plt.subplots(figsize=(max(7.0, 1.8 * len(sessions)), 4.2))
    for i, arch in enumerate(archs):
        res = results[arch]
        sess_arr = np.array(res.sessions)
        yt = np.array(res.y_true)
        yp = np.array(res.y_pred)
        accs = [
            float((yt[sess_arr == s] == yp[sess_arr == s]).mean())
            if (sess_arr == s).any()
            else 0.0
            for s in sessions
        ]
        offset = (i - (len(archs) - 1) / 2.0) * w
        ax.bar(x + offset, accs, width=w, label=res.arch_label)
    ax.set_xticks(x)
    ax.set_xticklabels(sessions, rotation=20, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy")
    ax.set_title("Generalization per session (out-of-fold)")
    ax.legend(frameon=False)
    plt.tight_layout()
    return fig


def plot_learning_curves(results: dict[str, CVResult]):
    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(5.4 * n, 6.2), squeeze=False, sharex=True)
    for col, (arch, res) in enumerate(results.items()):
        ax_loss, ax_acc = axes[0, col], axes[1, col]
        for h in res.histories:
            if "loss" in h:
                ax_loss.plot(h["loss"], color="C0", alpha=0.25)
            if "val_loss" in h:
                ax_loss.plot(h["val_loss"], color="C1", alpha=0.35)
            if "accuracy" in h:
                ax_acc.plot(h["accuracy"], color="C0", alpha=0.25)
            if "val_accuracy" in h:
                ax_acc.plot(h["val_accuracy"], color="C1", alpha=0.35)
        ax_loss.set_title(f"{res.arch_label} - Loss")
        ax_loss.set_ylabel("loss")
        ax_loss.plot([], [], color="C0", label="train")
        ax_loss.plot([], [], color="C1", label="val")
        ax_loss.legend(frameon=False, fontsize=8)
        ax_acc.set_title(f"{res.arch_label} - Accuracy")
        ax_acc.set_ylabel("accuracy")
        ax_acc.set_xlabel("epoch")
        ax_acc.set_ylim(0, 1.05)
    plt.tight_layout()
    return fig


def plot_reliability_curves(results: dict[str, CVResult], n_bins: int = 10):
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for arch, res in results.items():
        proba = res.proba_array
        cls_to_idx = {c: i for i, c in enumerate(res.classes)}
        yi = np.array([cls_to_idx[c] for c in res.y_true])
        conf = proba.max(axis=1)
        correct = (proba.argmax(axis=1) == yi).astype(np.float64)
        xs, ys = [], []
        for b in range(n_bins):
            lo, hi = bins[b], bins[b + 1]
            mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
            if mask.any():
                xs.append(conf[mask].mean())
                ys.append(correct[mask].mean())
        ece = expected_calibration_error(res.y_true, proba, res.classes, n_bins)
        ax.plot(xs, ys, "o-", label=f"{res.arch_label} (ECE={ece:.3f})")
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title("Reliability / calibration diagram")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    return fig


def plot_threshold_tradeoff(
    results: dict[str, CVResult], none_id: str = "none"
):
    """For presentation control: gesture recall vs false triggers on `none` across confidence thresholds."""
    thresholds = np.linspace(0.50, 0.99, 25)
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    for arch, res in results.items():
        proba = res.proba_array
        classes = np.array(res.classes)
        yt = np.asarray(res.y_true)
        none_mask = yt == none_id
        gest_mask = ~none_mask
        if not none_mask.any() or not gest_mask.any():
            continue
        conf = proba.max(axis=1)
        pred = classes[proba.argmax(axis=1)]
        fprs, recalls = [], []
        for thr in thresholds:
            triggered = (pred != none_id) & (conf >= thr)
            fprs.append(float(triggered[none_mask].mean()))
            recalls.append(float((triggered[gest_mask] & (pred[gest_mask] == yt[gest_mask])).mean()))
        ax.plot(fprs, recalls, "o-", markersize=4, label=res.arch_label)
    ax.set_xlabel("False trigger rate on 'none' (lower is better)")
    ax.set_ylabel("Correct gesture recall (higher is better)")
    ax.set_title("Confidence-threshold trade-off (0.50 → 0.99)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    return fig


def plot_prototype_space(
    proto_info: dict, y_true: list[str] | np.ndarray, classes: list[str]
):
    """Visualize Variant B learned prototypes & sample embeddings via 2D PCA."""
    emb = proto_info["embeddings"]
    protos = proto_info["prototypes"]
    p_cls = proto_info["proto_classes"]
    yt = np.asarray(y_true)

    pca = PCA(n_components=2, random_state=0)
    all_pts = np.vstack([emb, protos])
    proj = pca.fit_transform(all_pts)
    emb_2d = proj[: len(emb)]
    proto_2d = proj[len(emb) :]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    ax = axes[0]
    for i, c in enumerate(classes):
        m = yt == c
        if m.any():
            ax.scatter(emb_2d[m, 0], emb_2d[m, 1], s=24, alpha=0.55, color=f"C{i}", label=c)
        pm = p_cls == c
        if pm.any():
            ax.scatter(
                proto_2d[pm, 0],
                proto_2d[pm, 1],
                s=190,
                marker="*",
                color=f"C{i}",
                edgecolor="black",
                linewidth=0.8,
                label=f"{c} prototype",
            )
    ax.set_title(
        f"Variant B Embedding & Prototypes (PCA)\n"
        f"PC1={pca.explained_variance_ratio_[0]:.1%}, PC2={pca.explained_variance_ratio_[1]:.1%}"
    )
    ax.legend(frameon=False, fontsize=7, ncol=2)

    # Right: distance-to-nearest-prototype distribution
    ax2 = axes[1]
    nearest_cls = p_cls[proto_info["nearest_proto"]]
    correct = nearest_cls == yt
    dists = proto_info["nearest_dist"]
    if correct.any():
        ax2.hist(dists[correct], bins=18, alpha=0.65, color="C2", label="correct")
    if (~correct).any():
        ax2.hist(dists[~correct], bins=18, alpha=0.65, color="C3", label="misclassified")
    ax2.set_xlabel("Distance to nearest prototype")
    ax2.set_ylabel("Count")
    ax2.set_title("Nearest-prototype distance distribution")
    ax2.legend(frameon=False)

    plt.tight_layout()
    return fig


def save_evaluation_report(comparison: dict, name: str) -> Path:
    """Save comparison summary JSON to `data/processed/<name>_evaluation.json`."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / f"{name}_evaluation.json"
    path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
