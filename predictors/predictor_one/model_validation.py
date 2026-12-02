
"""
Habitable-world-ML: Model Validation

Author: Victor

Purpose:
Evaluate the three base ML classifiers using the same historical
training and validation data.

Generates:
1. Confusion matrices
2. Precision-Recall curves
3. ROC curves
4. Probability calibration plots

The post-September-2026 holdout remains untouched.

Run:
    python3 src/model_validation.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve

import sys

# Import existing project files. (Files inside the scripts folder)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from prepare_toi import (
    DEFAULT_CUTOFF,
    DEFAULT_VAL_START,
    fetch_toi,
    split_toi,
)

from get_features import FEATURES, LABEL, get_X
from train_models import create_models

CUTOFF = pd.Timestamp(DEFAULT_CUTOFF)
VAL_START = pd.Timestamp(DEFAULT_VAL_START)


# Use the same purple theme as the existing figures.
COLORS = {
    "SVM": "#4D1434",
    "Random Forest": "#946781",
    "Gradient Boosting": "#C489A6",
}

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "predictor_one"
OUTPUT = OUTPUT_DIR / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)


def save_plot(filename):
    """Save each figure in the project's outputs predictor one folder."""
    plt.tight_layout()
    plt.savefig(
        OUTPUT / filename,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Saved: {OUTPUT / filename}")


def plot_confusion_matrices(y_true, predictions):
    """Show correct and incorrect classifications for each model."""

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for ax, (name, y_pred) in zip(
        axes, predictions.items()
    ):
        cm = confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Not Planet", "Planet"]
        )

        display.plot(
            ax=ax,
            cmap="Purples",
            colorbar=False,
            values_format="d"
        )

        ax.set_title(name, fontweight="bold")

    fig.suptitle(
        "Confusion Matrices - NASA TESS Validation",
        fontsize=15,
        fontweight="bold"
    )

    save_plot("confusion_matrices.png")


def plot_precision_recall(y_true, probabilities):
    """Compare precision and recall across decision thresholds."""

    plt.figure(figsize=(9, 6))

    for name, scores in probabilities.items():
        precision, recall, _ = precision_recall_curve(
            y_true, scores
        )

        ap = average_precision_score(
            y_true, scores
        )

        plt.plot(
            recall,
            precision,
            color=COLORS[name],
            linewidth=2,
            label=f"{name} (AP={ap:.3f})"
        )

    # The positive-class frequency is the random-ranking baseline.
    baseline = np.mean(y_true)

    plt.axhline(
        baseline,
        color="gray",
        linestyle="--",
        label=f"Class prevalence ({baseline:.3f})"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves", fontweight="bold")
    plt.legend()
    plt.grid(alpha=0.15)

    save_plot("precision_recall_curves.png")


def plot_roc(y_true, probabilities):
    """Compare true-positive rates and false-positive rates."""

    plt.figure(figsize=(9, 6))

    for name, scores in probabilities.items():
        fpr, tpr, _ = roc_curve(y_true, scores)

        auc = roc_auc_score(y_true, scores)

        plt.plot(
            fpr,
            tpr,
            color=COLORS[name],
            linewidth=2,
            label=f"{name} (AUC={auc:.3f})"
        )

    # A diagonal represents random discrimination.
    plt.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="gray",
        label="Random classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves", fontweight="bold")
    plt.legend()
    plt.grid(alpha=0.15)

    save_plot("roc_curves.png")


def plot_calibration(y_true, probabilities):
    """Check whether predicted probabilities match observed outcomes.

    For example, candidates scored around 0.8 should be real planets
    approximately 80% of the time if the probabilities are calibrated.
    """

    plt.figure(figsize=(9, 6))

    plt.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="gray",
        label="Perfect calibration"
    )

    for name, scores in probabilities.items():
        observed, predicted = calibration_curve(
            y_true,
            scores,
            n_bins=8,
            strategy="quantile"
        )

        plt.plot(
            predicted,
            observed,
            marker="o",
            color=COLORS[name],
            linewidth=2,
            label=name
        )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Planet Frequency")
    plt.title("Probability Calibration", fontweight="bold")
    plt.legend()
    plt.grid(alpha=0.15)

    save_plot("probability_calibration.png")


def main():
    print("\nLoading NASA TESS dataset...")

    # STEP 1: Reuse the team's existing chronological split.
    df = fetch_toi()
    parts = split_toi(df, CUTOFF, VAL_START)

    train = parts["train"]
    val = parts["val"]

    # Do not use the answer column as an input.
    assert LABEL not in FEATURES

    # Keep the final holdout separate.
    assert (train["toi_created"] < CUTOFF).all()
    assert (val["toi_created"] < CUTOFF).all()

    X_train = get_X(train)
    X_val = get_X(val)

    y_train = train["is_planet"]
    y_val = val["is_planet"]

    if y_train.nunique() != 2 or y_val.nunique() != 2:
        raise ValueError(
            "Both training and validation must contain two classes."
        )

    print(f"Training records: {len(train)}")
    print(f"Validation records: {len(val)}")

    predictions = {}
    probabilities = {}
    calibration_results = []

    # STEP 2: Train each model on identical training data.
    for name, model in create_models().items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        # Store the predictions for all validation graphs.
        predictions[name] = model.predict(X_val)
        probabilities[name] = model.predict_proba(
            X_val
        )[:, 1]

        # Brier score evaluates probability quality.
        # Lower is better.
        brier = brier_score_loss(
            y_val, probabilities[name]
        )

        calibration_results.append({
            "Model": name,
            "Brier Score": brier
        })

        print(f"Brier Score: {brier:.4f}")

    # STEP 3: Generate the four visualization figures.
    print("\nGenerating validation visualizations...")

    plot_confusion_matrices(y_val, predictions)
    plot_precision_recall(y_val, probabilities)
    plot_roc(y_val, probabilities)
    plot_calibration(y_val, probabilities)

    # STEP 4: Save probability-quality metrics.
    pd.DataFrame(calibration_results).to_csv(
        OUTPUT_DIR / "calibration_results.csv",
        index=False
    )

    print("\nValidation complete.")
    print("Saved: outputs/predictor_one/calibration_results.csv")


if __name__ == "__main__":
    main()
