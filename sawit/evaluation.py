"""Metrik evaluasi (termasuk ukuran ordinal) dan plot."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from . import config as C


def ordinal_metrics(y_true, y_pred) -> dict:
    """MAE ordinal dan proporsi kesalahan yang jatuh ke kelas bersebelahan (Bab 2.8)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    diff = np.abs(y_true - y_pred)
    errors = diff[diff > 0]
    return {
        "mae_ordinal": float(diff.mean()),
        "n_errors": int(errors.size),
        "adjacent_error_ratio": float((errors == 1).mean()) if errors.size else float("nan"),
    }


def evaluate(y_true, y_pred, labels=range(5)) -> dict:
    labels = list(labels)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f),
    }
    out.update(ordinal_metrics(y_true, y_pred))
    return out


def report_frame(y_true, y_pred, names=C.CLASS_NAMES):
    import pandas as pd
    rep = classification_report(y_true, y_pred, labels=list(range(len(names))),
                                target_names=names, output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T


def plot_confusion(y_true, y_pred, path, title, names=C.CLASS_NAMES) -> np.ndarray:
    """Simpan confusion matrix (jumlah dan ternormalisasi per baris) berdampingan."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mat, fmt, sub in ((axes[0], cm, "d", "Jumlah"), (axes[1], norm, ".2f", "Proporsi per kelas sebenarnya")):
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Sebenarnya")
        ax.set_title(sub)
        thr = mat.max() / 2 if mat.max() else 0
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
                        color="white" if mat[i, j] > thr else "black", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm
