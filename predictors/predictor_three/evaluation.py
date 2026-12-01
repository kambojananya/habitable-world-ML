"""
Habitable-world-ML: validation helpers for predictor three

Metrics, bootstrap intervals and figures used by train_stack.py:
  * confusion matrices (counts at a chosen decision threshold)
  * precision, recall, F1, accuracy
  * PR-AUC and ROC-AUC with bootstrap 95% intervals
  * Brier score and a reliability (calibration) plot
  * precision-recall and ROC curves

The validation set is small, so the intervals matter: a gap between two models
is only worth trusting when their intervals clearly separate.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Purple colour theme.
COLORS = ["#946781", "#C489A6", "#4D1434", "#9D9DA8"]


def _safe(metric, y, p):
    """AUC-type metrics are undefined when only one class is present."""
    if len(np.unique(y)) < 2:
        return np.nan
    return metric(y, p)


def bootstrap_interval(y, p, metric, n_boot=1000, seed=42):
    """95% bootstrap interval of an AUC-type metric."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)

    values = []
    for _ in range(n_boot):
        sample = rng.integers(0, len(y), len(y))
        if len(np.unique(y[sample])) < 2:
            continue
        values.append(metric(y[sample], p[sample]))

    if not values:
        return np.nan, np.nan
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def best_f1_threshold(y, p):
    """Decision threshold with the best F1, to be chosen on TRAINING data only."""
    y, p = np.asarray(y), np.asarray(p)
    if len(np.unique(y)) < 2:
        return 0.5

    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def metrics_row(name, subset, y, p, threshold=0.5, n_boot=1000):
    """One line of the results table for one model on one set of rows."""
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    pr_low, pr_high = bootstrap_interval(y, p, average_precision_score, n_boot)
    roc_low, roc_high = bootstrap_interval(y, p, roc_auc_score, n_boot)

    return {
        "model": name,
        "subset": subset,
        "rows": len(y),
        "planet_share": round(float(y.mean()), 3),
        "threshold": round(float(threshold), 3),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "pr_auc": _safe(average_precision_score, y, p),
        "pr_auc_low": pr_low,
        "pr_auc_high": pr_high,
        "roc_auc": _safe(roc_auc_score, y, p),
        "roc_auc_low": roc_low,
        "roc_auc_high": roc_high,
        "brier": brier_score_loss(y, p),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def plot_confusion_matrices(y, probabilities, thresholds, path, title):
    """One confusion matrix per model, each at its own decision threshold."""
    fig, axes = plt.subplots(1, len(probabilities), figsize=(5 * len(probabilities), 4.5),
                             squeeze=False)

    for ax, (name, p) in zip(axes[0], probabilities.items()):
        pred = (np.asarray(p) >= thresholds[name]).astype(int)
        cm = confusion_matrix(y, pred, labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["Not planet", "Planet"]).plot(
            ax=ax, cmap="Purples", colorbar=False, values_format="d"
        )
        ax.set_title(f"{name}\nthreshold {thresholds[name]:.2f}", fontweight="bold")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    _save(fig, path)


def plot_pr_roc(y, probabilities, pr_path, roc_path):
    """Precision-recall and ROC curves for all models in one figure each."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        print("Only one class in the validation rows, curves skipped.")
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    for color, (name, p) in zip(COLORS, probabilities.items()):
        precision, recall, _ = precision_recall_curve(y, p)
        ax.plot(recall, precision, color=color, linewidth=2,
                label=f"{name} (AP={average_precision_score(y, p):.3f})")
    ax.axhline(y.mean(), color="gray", linestyle="--",
               label=f"Planet share ({y.mean():.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.15)
    _save(fig, pr_path)

    fig, ax = plt.subplots(figsize=(8, 6))
    for color, (name, p) in zip(COLORS, probabilities.items()):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{name} (AUC={roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC Curves", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.15)
    _save(fig, roc_path)


def plot_calibration(y, probabilities, path):
    """Do predicted probabilities match how often candidates are real planets?"""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return

    n_bins = int(min(8, max(3, len(y) // 30)))

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    for color, (name, p) in zip(COLORS, probabilities.items()):
        observed, predicted = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
        ax.plot(predicted, observed, marker="o", color=color, linewidth=2, label=name)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed planet frequency")
    ax.set_title("Probability Calibration", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.15)
    _save(fig, path)


def results_table(rows):
    """List of metrics_row() dicts -> DataFrame."""
    return pd.DataFrame(rows)