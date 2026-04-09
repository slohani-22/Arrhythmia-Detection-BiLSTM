"""
evaluate.py

Post-training evaluation: computes classification metrics and saves
confusion-matrix figures to the results/ directory.

Metrics reported (mirroring what is visible in MATLAB's confusionchart):
    Accuracy, Precision, Recall, F1-score  — all for the AFib (positive) class
    Full classification report             — per-class breakdown
    Confusion matrix                       — raw counts + row-normalised (%)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)

from train import build_dataloader

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

CLASS_NAMES = ["Normal", "AFib"]


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict(model:      nn.Module,
            X:          np.ndarray,
            batch_size: int,
            device:     torch.device) -> np.ndarray:
    """
    Run inference on `X` and return predicted class indices.

    Parameters
    ----------
    model      : trained BiLSTMClassifier
    X          : float32 array, shape (N, seq_len) or (N, seq_len, F)
    batch_size : inference batch size (can be larger than training batch)
    device     : torch.device

    Returns
    -------
    y_pred : np.ndarray, shape (N,), int64
    """
    # Dummy labels (zeros) — required by build_dataloader but ignored here
    dummy_y = np.zeros(len(X), dtype=np.int64)
    loader  = build_dataloader(X, dummy_y, batch_size=batch_size, shuffle=False)

    model.eval()
    predictions: list[np.ndarray] = []

    with torch.no_grad():
        for X_batch, _ in loader:
            X_batch = X_batch.to(device)
            logits  = model(X_batch)                   # (batch, num_classes)
            preds   = logits.argmax(dim=1).cpu().numpy()
            predictions.append(preds)

    return np.concatenate(predictions)


# ---------------------------------------------------------------------------
# Metrics + confusion matrix
# ---------------------------------------------------------------------------

def evaluate(model:      nn.Module,
             X:          np.ndarray,
             y_true:     np.ndarray,
             batch_size: int,
             device:     torch.device,
             model_name: str) -> dict:
    """
    Evaluate a trained model: compute metrics, print a report, and save a
    confusion-matrix figure to results/<model_name>_confusion_matrix.png.

    Parameters
    ----------
    model      : trained BiLSTMClassifier
    X          : float32 array — test inputs
    y_true     : int64  array — ground-truth labels
    batch_size : inference batch size
    device     : torch.device
    model_name : string used for labelling and file naming

    Returns
    -------
    metrics : dict with keys accuracy, precision, recall, f1
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    y_pred = predict(model, X, batch_size, device)

    metrics = {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred,
                                           pos_label=1, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred,
                                        pos_label=1, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred,
                                    pos_label=1, zero_division=0)),
    }

    # --- Console report ---
    sep = "=" * 52
    print(f"\n{sep}")
    print(f"  {model_name}")
    print(sep)
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}   (positive class = AFib)")
    print(f"  Recall    : {metrics['recall']:.4f}   (positive class = AFib)")
    print(f"  F1 Score  : {metrics['f1']:.4f}   (positive class = AFib)")
    print()
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    _save_confusion_matrix(y_true, y_pred, model_name)

    return metrics


def _save_confusion_matrix(y_true: np.ndarray,
                           y_pred: np.ndarray,
                           model_name: str) -> None:
    """
    Save a side-by-side confusion matrix figure (raw counts + normalised %).
    Mirrors MATLAB's confusionchart with ColumnSummary and RowSummary.
    """
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(model_name, fontsize=14, fontweight="bold")

    for ax, data, fmt, subtitle in zip(
        axes,
        [cm,      cm_norm],
        ["d",     ".1%"  ],
        ["Counts", "Row-Normalised"],
    ):
        sns.heatmap(
            data,
            annot=True, fmt=fmt,
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            linewidths=0.5,
            ax=ax,
        )
        ax.set_xlabel("Predicted label", fontsize=11)
        ax.set_ylabel("True label",      fontsize=11)
        ax.set_title(subtitle,           fontsize=11)

    plt.tight_layout()

    save_path = os.path.join(RESULTS_DIR, f"{model_name}_confusion_matrix.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[evaluate] Confusion matrix saved → '{save_path}'")


# ---------------------------------------------------------------------------
# Summary file
# ---------------------------------------------------------------------------

def save_metrics_summary(all_metrics: dict,
                         filename:    str = "metrics_summary.txt") -> None:
    """
    Write a plain-text side-by-side comparison of all models' metrics.

    Parameters
    ----------
    all_metrics : dict mapping model_name → metrics dict
    filename    : output filename inside results/
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)

    with open(path, "w") as fh:
        fh.write("AFib BiLSTM — Evaluation Summary\n")
        fh.write("=" * 52 + "\n\n")
        for model_name, metrics in all_metrics.items():
            fh.write(f"{model_name}\n")
            fh.write("-" * 40 + "\n")
            for key, val in metrics.items():
                fh.write(f"  {key:<12}: {val:.4f}\n")
            fh.write("\n")

    print(f"[evaluate] Summary saved → '{path}'")
