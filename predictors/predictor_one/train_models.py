
"""
Habitable-world-ML
Training and Comparing Three Machine Learning Models

Models:
1. Support Vector Machine (SVM)
2. Random Forest
3. Gradient Boosting

Purpose:
Predict whether a NASA TESS candidate is a real planet.

The same training and validation datasets are used
for all three models to ensure a fair comparison.
"""

from pathlib import Path

import pandas as pd

from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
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

CUTOFF = pd.Timestamp(DEFAULT_CUTOFF)
VAL_START = pd.Timestamp(DEFAULT_VAL_START)



def create_models():
    """Create the three machine learning classifiers."""

    # MODEL 1: SVM
    # StandardScaler normalizes features before SVM training.
    # Calibration provides estimated planet probabilities.
    svm = make_pipeline(
        SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        ),
        StandardScaler(),
        CalibratedClassifierCV(
            estimator=SVC(
                kernel="rbf",
                random_state=42,
            ),
            method="sigmoid",
            cv=3,
        ),
    )

    # MODEL 2: RANDOM FOREST
    # Combines many decision trees to reduce prediction variance.
    random_forest = make_pipeline(
        SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        ),
        RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
    )

    # MODEL 3: GRADIENT BOOSTING
    # Builds decision trees sequentially to improve predictions.
    gradient_boosting = make_pipeline(
        SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        ),
        GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        ),
    )

    return {
        "SVM": svm,
        "Random Forest": random_forest,
        "Gradient Boosting": gradient_boosting,
    }


def evaluate_model(name, model, X_val, y_val):
    """Calculate classification metrics on validation data."""

    # Predict which candidates are real planets.
    predictions = model.predict(X_val)

    # Probability that a candidate belongs to class 1 (planet).
    probabilities = model.predict_proba(X_val)[:, 1]

    # Confusion matrix:
    # TN = correctly rejected false positives
    # FP = false positives predicted as planets
    # FN = real planets missed
    # TP = correctly identified planets
    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    results = {
        "Model": name,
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
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }

    return results


def main():
    print("\nLoading NASA TESS dataset...")

    # STEP 1: Download or load the cached NASA dataset.
    df = fetch_toi()

    # STEP 2: Use the team's chronological data split.
    parts = split_toi(df, CUTOFF, VAL_START)

    train = parts["train"]
    val = parts["val"]

    print(f"Training samples: {len(train)}")
    print(f"Validation samples: {len(val)}")

    # STEP 3: Select the same eleven features for each model.
    # The disposition label must never be an input.
    assert LABEL not in FEATURES

    X_train = get_X(train)
    X_val = get_X(val)

    y_train = train["is_planet"]
    y_val = val["is_planet"]

    # STEP 4: Train and compare all three models.
    results = []

    for name, model in create_models().items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        scores = evaluate_model(
            name, model, X_val, y_val
        )

        results.append(scores)

        print(f"Accuracy:  {scores['Accuracy']:.4f}")
        print(f"Precision: {scores['Precision']:.4f}")
        print(f"Recall:    {scores['Recall']:.4f}")
        print(f"F1 Score:  {scores['F1']:.4f}")
        print(f"PR-AUC:    {scores['PR-AUC']:.4f}")
        print(f"ROC-AUC:   {scores['ROC-AUC']:.4f}")

    # STEP 5: Display the model comparison table.
    comparison = pd.DataFrame(results)

    print("\n========== MODEL COMPARISON ==========")
    print(comparison.round(4).to_string(index=False))

    # STEP 6: Save the model comparison to a CSV.
    OUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "predictor_one"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUT_DIR / "model_comparison.csv"
    comparison.to_csv(output_file, index=False)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
