
"""
Habitable-world-ML
Machine Learning Model Training

Author: Victor

Purpose:
Train a Support Vector Machine (SVM) to predict
whether NASA TESS candidates are real planets.

This file reuses the team's existing data.py
and features.py without modifying them.
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)

import data
import features


def main():

    # STEP 1: Load the NASA TESS dataset.
    print("Loading NASA TESS dataset...")

    df = data.fetch_toi()

    # STEP 2: Split the dataset using the team's existing rules.
    parts = data.split_toi(df)

    train = parts["train"]
    val = parts["val"]

    print(f"Training samples: {len(train)}")
    print(f"Validation samples: {len(val)}")

    # STEP 3: Select the 11 input features.
    # tfopwg_disp is excluded to prevent label leakage.
    X_train = features.get_X(train)
    X_val = features.get_X(val)

    # 1 means planet, 0 means false positive.
    y_train = train["is_planet"]
    y_val = val["is_planet"]

    # STEP 4: Build the SVM preprocessing pipeline.
    # Missing values are filled using training medians.
    # Scaling puts features on comparable numerical scales.
    svm_model = make_pipeline(
        SimpleImputer(
            strategy="median",
            keep_empty_features=True
        ),
        StandardScaler(),
        SVC(
            kernel="rbf",
            probability=True,
            random_state=42
        )
    )

    # STEP 5: Train SVM.
    print("\nTraining SVM...")

    svm_model.fit(X_train, y_train)

    # STEP 6: Predict on unseen validation data.
    predictions = svm_model.predict(X_val)

    # Probability that each candidate is a real planet.
    probabilities = svm_model.predict_proba(X_val)[:, 1]

    # STEP 7: Evaluate model performance.
    print("\nSVM MODEL RESULTS")

    print("Accuracy:",
          accuracy_score(y_val, predictions))

    print("Precision:",
          precision_score(y_val, predictions, zero_division=0))

    print("Recall:",
          recall_score(y_val, predictions, zero_division=0))

    print("F1 Score:",
          f1_score(y_val, predictions, zero_division=0))

    print("PR-AUC:",
          average_precision_score(y_val, probabilities))


if __name__ == "__main__":
    main()
