
"""
Habitable-world-ML: Stacking Ensemble

Base models:
    1. SVM
    2. Random Forest
    3. Gradient Boosting

Meta-model:
    Random Forest

Uses chronological out-of-fold predictions for training.
Evaluates the ensemble on the original validation period.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
)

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


def get_probabilities(models, X):
    """Collect planet probabilities from all three models."""

    predictions = []

    for model in models.values():
        # Class 1 represents a real planet.
        probability = model.predict_proba(X)[:, 1]
        predictions.append(probability)

    # Create three columns for the meta-model.
    return np.column_stack(predictions)


def main():

    print("\nLoading NASA TESS data...")

    df = fetch_toi()
    parts = split_toi(df, CUTOFF, VAL_START)

    # Sort historical training records chronologically.
    train = parts["train"].sort_values(
        "toi_created"
    ).reset_index(drop=True)

    val = parts["val"].copy()

    # Never train using the future holdout dataset.
    assert (train["toi_created"] < CUTOFF).all()
    assert (val["toi_created"] < CUTOFF).all()
    assert LABEL not in FEATURES

    X_train = get_X(train)
    y_train = train["is_planet"].to_numpy()

    X_val = get_X(val)
    y_val = val["is_planet"].to_numpy()

    print(f"Training: {len(train)}")
    print(f"Validation: {len(val)}")

    # STEP 1: Generate chronological out-of-fold predictions.
    # Each fold trains on earlier dates and predicts later dates.
    splitter = TimeSeriesSplit(n_splits=5)

    meta_X = []
    meta_y = []

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(X_train), start=1
    ):

        print(f"\nTraining stacking fold {fold}...")

        X_fold_train = X_train.iloc[train_idx]
        X_fold_test = X_train.iloc[test_idx]

        y_fold_train = y_train[train_idx]

        # Classifiers need both classes to learn.
        if len(np.unique(y_fold_train)) < 2:
            print("Skipping fold: only one training class")
            continue

        fold_models = create_models()

        for name, model in fold_models.items():
            print(f"  Training {name}")
            model.fit(X_fold_train, y_fold_train)

        # Predictions are made on rows not used for fitting.
        fold_predictions = get_probabilities(
            fold_models, X_fold_test
        )

        meta_X.append(fold_predictions)
        meta_y.append(y_train[test_idx])

    if not meta_X:
        raise ValueError("No usable stacking folds.")

    meta_X = np.vstack(meta_X)
    meta_y = np.concatenate(meta_y)

    if len(np.unique(meta_y)) < 2:
        raise ValueError("Meta-model requires both classes.")

    # STEP 2: Train Random Forest meta-model.
    print("\nTraining Random Forest meta-model...")

    meta_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )

    meta_model.fit(meta_X, meta_y)

    # STEP 3: Retrain base models on all historical training data.
    print("\nTraining final base models...")

    final_models = create_models()

    for name, model in final_models.items():
        print(f"Training {name}")
        model.fit(X_train, y_train)

    # STEP 4: Generate validation predictions from base models.
    validation_meta_X = get_probabilities(
        final_models, X_val
    )

    # STEP 5: Predict using the trained meta-model.
    probabilities = meta_model.predict_proba(
        validation_meta_X
    )[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    # STEP 6: Evaluate the stacking ensemble.
    results = {
        "Model": "Stacking Ensemble",
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "PR-AUC": average_precision_score(
            y_val, probabilities
        ),
        "ROC-AUC": roc_auc_score(
            y_val, probabilities
        ),
    }

    print("\n========== STACKING RESULTS ==========")

    for metric, value in results.items():
        if metric == "Model":
            print(f"{metric}: {value}")
        else:
            print(f"{metric}: {value:.4f}")

    # STEP 7: Save stacking evaluation results.
    OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "predictor_one"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([results]).to_csv(
        OUTPUT_DIR / "stacking_results.csv",
        index=False,
    )

    print("\nSaved: outputs/predictor_one/stacking_results.csv")


if __name__ == "__main__":
    main()
