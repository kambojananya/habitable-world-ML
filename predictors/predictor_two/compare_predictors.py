"""Compare the plausibility predictors on the time-based validation slice.

Reports PR-AUC (with a bootstrap interval), ROC-AUC, Brier score and
precision/recall/F1 at 0.5, plus a reliability-curve plot. Models are fit on
the training slice only. The post-cutoff rows are never touched here.

Usage (from the repo root):  python3 src/compare_predictors.py [--refresh] [--raw-only]
"""
import argparse
import os
import pandas as pd

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)

import sys
from pathlib import Path
# Import existing project files. (Files inside the scripts folder)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from prepare_toi import (
    DEFAULT_CUTOFF,
    DEFAULT_VAL_START,
    fetch_toi,
    split_toi,
)

from get_features import FEATURES, LABEL, get_X

CUTOFF = pd.Timestamp(DEFAULT_CUTOFF)
VAL_START = pd.Timestamp(DEFAULT_VAL_START)

import predictors

OUT_DIR = Path(__file__).resolve().parents[2] / "outputs" /  "predictor_two"


def bootstrap_pr_auc(y_true, y_score, n=300, seed=0):
    """95% bootstrap interval for PR-AUC (the validation slice is small, so show the noise)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].sum() == 0:
            continue
        scores.append(average_precision_score(y_true[idx], y_score[idx]))
    return np.percentile(scores, [2.5, 97.5])


def evaluate(name, y_true, proba):
    lo, hi = bootstrap_pr_auc(y_true, proba)
    pred = (proba >= 0.5).astype(int)
    return {
        "model": name,
        "PR-AUC": average_precision_score(y_true, proba),
        "PR-lo": lo, "PR-hi": hi,
        "ROC-AUC": roc_auc_score(y_true, proba),
        "Brier": brier_score_loss(y_true, proba),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
    }


def print_table(rows):
    print(f"{'model':<22}{'PR-AUC':>8}{'  95% CI':>16}{'ROC-AUC':>9}{'Brier':>8}"
          f"{'prec':>7}{'rec':>7}{'f1':>7}")
    for r in rows:
        ci = f"[{r['PR-lo']:.3f},{r['PR-hi']:.3f}]"
        print(f"{r['model']:<22}{r['PR-AUC']:>8.3f}{ci:>16}{r['ROC-AUC']:>9.3f}"
              f"{r['Brier']:>8.3f}{r['precision']:>7.3f}{r['recall']:>7.3f}{r['f1']:>7.3f}")


def plot_reliability(y_val, probas, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping the reliability plot")
        return
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="perfectly calibrated")
    for name, p in probas.items():
        frac, mean_pred = calibration_curve(y_val, p, n_bins=8, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", label=name)
    ax.set_xlabel("predicted probability of planet")
    ax.set_ylabel("observed fraction of planets")
    ax.set_title("Reliability curves (validation slice)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"saved {os.path.abspath(path)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="re-download the TOI table")
    parser.add_argument("--raw-only", action="store_true", help="skip calibration (debugging)")
    args = parser.parse_args()

    df = fetch_toi(refresh=args.refresh)
    parts = split_toi(df, CUTOFF, VAL_START)
    train, val = parts["train"], parts["val"]
    assert train["toi_created"].max() < CUTOFF and val["toi_created"].max() < CUTOFF
    assert LABEL not in FEATURES

    X_train, X_val = get_X(train), get_X(val)
    y_train, y_val = train["is_planet"].to_numpy(), val["is_planet"].to_numpy()
    print(f"train {len(train)} (planets {y_train.mean():.1%})   "
          f"val {len(val)} (planets {y_val.mean():.1%})\n")

    rows, probas = [], {}

    # floor: the majority-class baseline from baseline.py
    dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)
    rows.append(evaluate("majority class", y_val, dummy.predict_proba(X_val)[:, 1]))

    for name, model in predictors.get_models(calibrate=not args.raw_only).items():
        model.fit(X_train, y_train)
        probas[name] = model.predict_proba(X_val)[:, 1]
        rows.append(evaluate(name, y_val, probas[name]))

    print_table(rows)
    print("\nModels:")
    for name, desc in predictors.DESCRIPTIONS.items():
        print(f"  {name:<14}{desc}")

    os.makedirs(OUT_DIR, exist_ok=True)
    plot_reliability(y_val, probas, os.path.join(OUT_DIR, "reliability_curves.png"))


if __name__ == "__main__":
    main()
