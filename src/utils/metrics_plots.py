"""
Reusable plotting utilities for model training and evaluation.

This module provides:
- plot_training_curves: accuracy/loss over epochs for train/val
- plot_confusion_matrix: confusion matrix with labels and normalization
- plot_roc_auc: ROC curve per class and micro/macro averages
- plot_precision_recall: Precision-Recall curve per class and average
- plot_sample_predictions: grid of sample predictions vs truths

Dependencies: matplotlib, seaborn, numpy, scikit-learn, pillow (optional for images)
"""

from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:  # only needed for type hints
    from PIL import Image

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)


def _to_numpy(array_like: Union[List[float], np.ndarray]) -> np.ndarray:
    if isinstance(array_like, np.ndarray):
        return array_like
    return np.asarray(list(array_like), dtype=float)


def plot_training_curves(
    history: Dict[str, Sequence[float]],
    *,
    fig_size: Tuple[int, int] = (10, 4),
    title: Optional[str] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Plot training/validation accuracy and loss curves.

    Expected keys in `history` (any missing key will be skipped):
    - 'train_acc', 'val_acc'
    - 'train_loss', 'val_loss'
    """
    metrics = [
        ("acc", ["train_acc", "val_acc"], "Accuracy"),
        ("loss", ["train_loss", "val_loss"], "Loss"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=fig_size)
    if title:
        fig.suptitle(title)

    for ax, (name, keys, ylabel) in zip(axes, metrics):
        plotted_any = False
        for key in keys:
            if key in history and history[key] is not None:
                y = _to_numpy(history[key])
                x = np.arange(1, len(y) + 1)
                ax.plot(x, y, label=key)
                plotted_any = True
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if plotted_any:
            ax.legend()
        else:
            ax.text(0.5, 0.5, f"No {name} data", ha="center", va="center")

    fig.tight_layout()
    return fig, axes


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    class_names: Optional[List[str]] = None,
    normalize: bool = True,
    cmap: str = "Blues",
    fig_size: Tuple[int, int] = (6, 5),
    title: Optional[str] = "Confusion Matrix",
) -> Tuple[plt.Figure, plt.Axes]:
    y_true_np = np.asarray(y_true)
    y_pred_np = np.asarray(y_pred)

    cm = confusion_matrix(y_true_np, y_pred_np)
    cm_display = cm.astype(float)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True) + 1e-12
        cm_display = cm / row_sums

    num_classes = cm.shape[0]
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    fig, ax = plt.subplots(figsize=fig_size)
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    if title:
        ax.set_title(title + (" (normalized)" if normalize else ""))
    fig.tight_layout()
    return fig, ax


def plot_roc_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    class_names: Optional[List[str]] = None,
    micro_macro: bool = True,
    fig_size: Tuple[int, int] = (6, 5),
    title: Optional[str] = "ROC Curve",
) -> Tuple[plt.Figure, plt.Axes, Dict[str, float]]:
    """
    Plot ROC curves. Supports binary or multi-class (one-vs-rest) with one-hot y_true.

    - y_true: shape (n_samples,) for binary with labels {0,1} OR (n_samples, n_classes) one-hot
    - y_score: shape (n_samples,) for binary OR (n_samples, n_classes) with probabilities
    """
    y_true_np = np.asarray(y_true)
    y_score_np = np.asarray(y_score, dtype=float)

    # Standardize shapes
    if y_score_np.ndim == 1:
        # Binary case
        fpr, tpr, _ = roc_curve(y_true_np, y_score_np)
        auc = roc_auc_score(y_true_np, y_score_np)
        fig, ax = plt.subplots(figsize=fig_size)
        ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
        ax.plot([0, 0, 1], [0, 1, 1], linestyle="--", color="gray", alpha=0.4)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        if title:
            ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig, ax, {"auc": float(auc)}

    # Multiclass one-vs-rest
    if y_true_np.ndim == 1:
        # Convert labels to one-hot
        num_classes = y_score_np.shape[1]
        y_true_oh = np.eye(num_classes)[y_true_np.astype(int)]
    else:
        y_true_oh = y_true_np

    num_classes = y_score_np.shape[1]
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    fig, ax = plt.subplots(figsize=fig_size)
    aucs: Dict[str, float] = {}
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_oh[:, i], y_score_np[:, i])
        auc = roc_auc_score(y_true_oh[:, i], y_score_np[:, i])
        ax.plot(fpr, tpr, label=f"{class_names[i]} (AUC={auc:.3f})")
        aucs[class_names[i]] = float(auc)

    if micro_macro:
        # Micro-average
        fpr_micro, tpr_micro, _ = roc_curve(
            y_true_oh.ravel(), y_score_np.ravel()
        )
        auc_micro = roc_auc_score(y_true_oh, y_score_np, average="micro", multi_class="ovr")
        ax.plot(fpr_micro, tpr_micro, color="black", linestyle=":", label=f"micro (AUC={auc_micro:.3f})")
        aucs["micro"] = float(auc_micro)

        # Macro-average
        auc_macro = roc_auc_score(y_true_oh, y_score_np, average="macro", multi_class="ovr")
        aucs["macro"] = float(auc_macro)

    ax.plot([0, 0, 1], [0, 1, 1], linestyle="--", color="gray", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    if title:
        ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, ax, aucs


def plot_precision_recall(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    class_names: Optional[List[str]] = None,
    fig_size: Tuple[int, int] = (6, 5),
    title: Optional[str] = "Precision-Recall Curve",
) -> Tuple[plt.Figure, plt.Axes, Dict[str, float]]:
    """
    Plot Precision-Recall curves with Average Precision (AP).

    Accepts the same shapes as plot_roc_auc.
    """
    y_true_np = np.asarray(y_true)
    y_score_np = np.asarray(y_score, dtype=float)

    if y_score_np.ndim == 1:
        precision, recall, _ = precision_recall_curve(y_true_np, y_score_np)
        ap = average_precision_score(y_true_np, y_score_np)
        fig, ax = plt.subplots(figsize=fig_size)
        ax.plot(recall, precision, label=f"AP = {ap:.3f}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        if title:
            ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig, ax, {"ap": float(ap)}

    if y_true_np.ndim == 1:
        num_classes = y_score_np.shape[1]
        y_true_oh = np.eye(num_classes)[y_true_np.astype(int)]
    else:
        y_true_oh = y_true_np

    num_classes = y_score_np.shape[1]
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    fig, ax = plt.subplots(figsize=fig_size)
    aps: Dict[str, float] = {}
    for i in range(num_classes):
        precision, recall, _ = precision_recall_curve(y_true_oh[:, i], y_score_np[:, i])
        ap = average_precision_score(y_true_oh[:, i], y_score_np[:, i])
        ax.plot(recall, precision, label=f"{class_names[i]} (AP={ap:.3f})")
        aps[class_names[i]] = float(ap)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    if title:
        ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, ax, aps


def plot_sample_predictions(
    images: Sequence[Union[np.ndarray, "Image.Image"]],
    y_true: Sequence[Union[int, str]],
    y_pred: Sequence[Union[int, str]],
    *,
    class_names: Optional[List[str]] = None,
    max_samples: int = 16,
    cols: int = 4,
    show_correct_in_green: bool = True,
    fig_size: Tuple[int, int] = (10, 10),
    title: Optional[str] = "Sample Predictions",
) -> Tuple[plt.Figure, np.ndarray]:
    try:
        from PIL import Image  # type: ignore
    except Exception:  # pragma: no cover - optional dependency
        Image = None  # type: ignore

    n = min(len(images), len(y_true), len(y_pred), max_samples)
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=fig_size)
    axes = np.array(axes).reshape(rows, cols)
    if title:
        fig.suptitle(title)

    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        ax.axis("off")
        if idx >= n:
            continue

        img = images[idx]
        if Image is not None and hasattr(img, "resize"):
            imshow_data = img
        else:
            arr = np.asarray(img)
            if arr.ndim == 2:
                imshow_data = arr
            elif arr.ndim == 3 and arr.shape[2] in (1, 3, 4):
                imshow_data = arr
            else:
                imshow_data = arr.squeeze()

        ax.imshow(imshow_data)

        true_label = y_true[idx]
        pred_label = y_pred[idx]
        if class_names is not None:
            try:
                if isinstance(true_label, (int, np.integer)):
                    true_text = class_names[int(true_label)]
                else:
                    true_text = str(true_label)
                if isinstance(pred_label, (int, np.integer)):
                    pred_text = class_names[int(pred_label)]
                else:
                    pred_text = str(pred_label)
            except Exception:
                true_text = str(true_label)
                pred_text = str(pred_label)
        else:
            true_text = str(true_label)
            pred_text = str(pred_label)

        correct = str(true_text) == str(pred_text)
        color = "green" if (correct and show_correct_in_green) else "red"
        ax.set_title(f"T: {true_text}\nP: {pred_text}", color=color, fontsize=9)

    fig.tight_layout()
    return fig, axes


__all__ = [
    "plot_training_curves",
    "plot_confusion_matrix",
    "plot_roc_auc",
    "plot_precision_recall",
    "plot_sample_predictions",
]


