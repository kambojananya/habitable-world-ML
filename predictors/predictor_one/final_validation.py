
"""
Habitable-world-ML: Post-Cutoff Validation

Author: Victor
Branch: VictorB

Purpose:
1. Train the selected Random Forest on historical NASA data.
2. Test on labeled candidates added since September 1, 2026.
3. Predict plausibility for newly unresolved candidates.
4. Save predictions and an evaluation summary.

IMPORTANT:
Post-cutoff records must never enter model training.

Run:
    python3 src/final_validation.py
"""

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.metrics import recall_score

# Reuse existing project files.
import sys

# Import existing project files. (Files inside the scripts folder)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from prepare_toi import (
    DEFAULT_CUTOFF,
    DEFAULT_VAL_START,
    PLANET,
    NOT_PLANET,
    UNRESOLVED,
    fetch_toi,
    split_toi,
)

from get_features import FEATURES, LABEL, get_X
from train_models import create_models

CUTOFF = pd.Timestamp(DEFAULT_CUTOFF)
VAL_START = pd.Timestamp(DEFAULT_VAL_START)


from train_models import create_models


OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "predictor_one"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("\n========== FINAL NASA VALIDATION ==========")

    # STEP 1: Load the previously downloaded NASA dataset.
    # Do not refresh automatically during evaluation.
    # This helps keep the experiment reproducible.
    print("\nLoading NASA TESS dataset...")

    df = fetch_toi(refresh=False)

    # STEP 2: Split the dataset using the existing rules.
    parts = split_toi(df, CUTOFF, VAL_START)

    train = parts["train"].copy()
    post = parts["post_cutoff"].copy()

    # The validation records remain separate.
    # We do not use them to train this evaluation model.
    print(f"Historical training records: {len(train)}")
    print(f"New post-cutoff records: {len(post)}")

    # Prevent accidental training on newer records.
    assert (train["toi_created"] < CUTOFF).all()

    if not post.empty:
        assert (post["toi_created"] >= CUTOFF).all()

    # Prevent target leakage.
    assert LABEL not in FEATURES

    # STEP 3: Prepare the historical training data.
    X_train = get_X(train)
    y_train = train["is_planet"]

    if y_train.nunique() != 2:
        raise ValueError(
            "Training data requires both planet and non-planet labels."
        )

    # STEP 4: Build the same selected Random Forest pipeline.
    # This reuses the configuration from train_models.py.
    print("\nTraining selected Random Forest...")

    model = create_models()["Random Forest"]

    model.fit(X_train, y_train)

    # STEP 5: Separate newer labeled and unresolved records.
    labeled = post[
        post["tfopwg_disp"].isin(
            PLANET | NOT_PLANET
        )
    ].copy()

    unresolved = post[
        post["tfopwg_disp"].isin(UNRESOLVED)
    ].copy()

    print(f"\nNew labeled records: {len(labeled)}")
    print(f"New unresolved records: {len(unresolved)}")

    summary = []

    summary.append("HABITABLE-WORLD-ML FINAL VALIDATION")
    summary.append("=" * 45)
    summary.append(
        f"Evaluation timestamp (UTC): "
        f"{datetime.now(timezone.utc).isoformat()}"
    )
    summary.append(
        f"Creation-date cutoff: {CUTOFF.date()}"
    )
    summary.append(
        f"Historical training records: {len(train)}"
    )
    summary.append(f"Post-cutoff records: {len(post)}")
    summary.append(f"Labeled records: {len(labeled)}")
    summary.append(f"Unresolved records: {len(unresolved)}")
    summary.append("")

    # STEP 6: Evaluate newly labeled candidates.
    if not labeled.empty:

        print("\nEvaluating newly labeled planets...")

        X_test = get_X(labeled)

        # Convert disposition into binary ground truth.
        labeled["actual_label"] = (
            labeled["tfopwg_disp"]
            .isin(PLANET)
            .astype(int)
        )

        labeled["planet_probability"] = (
            model.predict_proba(X_test)[:, 1]
        )

        # Apply the previously used 0.5 threshold.
        labeled["predicted_label"] = (
            labeled["planet_probability"] >= 0.5
        ).astype(int)

        correct = (
            labeled["actual_label"]
            == labeled["predicted_label"]
        ).sum()

        print(f"Correct predictions: {correct}/{len(labeled)}")

        # Recall is meaningful if positive labels exist.
        positives = int(labeled["actual_label"].sum())

        if positives > 0:
            recall = recall_score(
                labeled["actual_label"],
                labeled["predicted_label"],
                zero_division=0
            )

            print(f"Observed positive-class recall: {recall:.4f}")
            summary.append(
                f"Positive-class recall: {recall:.4f}"
            )

        # With only one label class, discrimination metrics
        # such as ROC-AUC are undefined.
        if labeled["actual_label"].nunique() < 2:
            print(
                "ROC-AUC unavailable: only one outcome class."
            )

            summary.append(
                "ROC-AUC: undefined (only one label class)"
            )

            summary.append(
                "Precision and overall accuracy are not "
                "reported as generalization estimates."
            )

        # Save each labeled candidate and prediction.
        columns = [
            "toidisplay",
            "toi_created",
            "tfopwg_disp",
            "actual_label",
            "planet_probability",
            "predicted_label",
        ]

        labeled[columns].to_csv(
            OUTPUT_DIR / "post_cutoff_validation.csv",
            index=False
        )

        print("\nLabeled candidate predictions:")
        print(
            labeled[columns].to_string(index=False)
        )

    else:
        summary.append(
            "No labeled post-cutoff records available."
        )

        pd.DataFrame(columns=[
            "toidisplay", "toi_created",
            "tfopwg_disp", "actual_label",
            "planet_probability", "predicted_label"
        ]).to_csv(
            OUTPUT_DIR / "post_cutoff_validation.csv",
            index=False
        )

    # STEP 7: Predict the newer unresolved candidates.
    if not unresolved.empty:

        print("\nScoring unresolved candidates...")

        X_unresolved = get_X(unresolved)

        unresolved["planet_probability"] = (
            model.predict_proba(X_unresolved)[:, 1]
        )

        # Sort from the most plausible to least plausible.
        unresolved = unresolved.sort_values(
            "planet_probability",
            ascending=False
        ).copy()

        unresolved_columns = [
            "toidisplay",
            "toi_created",
            "tfopwg_disp",
            "pl_rade",
            "pl_insol",
            "planet_probability",
        ]

        unresolved[unresolved_columns].to_csv(
            OUTPUT_DIR / "post_cutoff_unresolved.csv",
            index=False
        )

        print("\nNew unresolved candidate predictions:")
        print(
            unresolved[unresolved_columns]
            .head(10)
            .to_string(index=False)
        )

    else:
        pd.DataFrame(columns=[
            "toidisplay", "toi_created",
            "tfopwg_disp", "pl_rade",
            "pl_insol", "planet_probability"
        ]).to_csv(
            OUTPUT_DIR / "post_cutoff_unresolved.csv",
            index=False
        )

    # STEP 8: Document limitations honestly.
    summary.extend([
        "",
        "KNOWN LIMITATIONS",
        "-" * 45,
        "1. The labeled holdout may be extremely small.",
        "2. Positive-only labels cannot test false-positive "
        "discrimination.",
        "3. Unresolved candidates have no ground-truth labels.",
        "4. TOI catalog properties and dispositions may have "
        "changed since their creation dates.",
        "5. Model probabilities are not direct measures of "
        "habitability.",
        "6. This experiment uses the fixed historical training "
        "slice, not post-cutoff records.",
    ])

    # STEP 9: Save the evaluation report.
    report_path = OUTPUT_DIR / "final_validation_summary.txt"

    report_path.write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8"
    )

    print("\n========== FILES GENERATED ==========")
    print("outputs/predictor_one/post_cutoff_validation.csv")
    print("outputs/predictor_one/post_cutoff_unresolved.csv")
    print("outputs/predictor_one/final_validation_summary.txt")

    print("\nFinal validation completed.")


if __name__ == "__main__":
    main()
