
"""
Habitable-world-ML: Habitability Scoring and Ranking

Author: Victor

Purpose:
1. Train the selected Random Forest plausibility model.
2. Score unresolved NASA candidates for Earth similarity.
3. Compare two ranking strategies.
4. Select the top candidates under an observation-slot budget.

Important:
This is a preliminary habitability-value heuristic.
It does NOT establish whether a planet is habitable.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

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


def habitability_score(df):
    """Calculate an Earth-similarity score between 0 and 1.

    A radius of 1 Earth radius and insolation of 1 Earth flux
    receive the highest score.

    The formula is a project-defined heuristic, not a
    scientifically validated habitability probability.
    """

    # Planet radius relative to Earth.
    radius = pd.to_numeric(
        df["pl_rade"], errors="coerce"
    ).to_numpy(dtype=float)

    # Stellar energy received relative to Earth.
    insolation = pd.to_numeric(
        df["pl_insol"], errors="coerce"
    ).to_numpy(dtype=float)

    # Missing or nonpositive measurements cannot be scored.
    valid = (
        np.isfinite(radius)
        & np.isfinite(insolation)
        & (radius > 0)
        & (insolation > 0)
    )

    scores = np.full(len(df), np.nan)

    # Earth-like values receive scores near 1.
    # Values farther from Earth decrease smoothly.
    scores[valid] = np.exp(
        -np.abs(np.log(radius[valid]))
        -np.abs(np.log(insolation[valid]))
    )

    return scores


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--budget",
        type=int,
        default=10,
        help="Number of available observation slots"
    )

    args = parser.parse_args()

    if args.budget < 1:
        parser.error("--budget must be at least 1")

    # STEP 1: Load NASA data.
    print("\nLoading NASA TESS data...")

    df = fetch_toi()
    parts = split_toi(df, CUTOFF, VAL_START)

    train = parts["train"].copy()
    unresolved = parts["unresolved"].copy()

    # Confirm that the training data is historical.
    assert (train["toi_created"] < CUTOFF).all()
    assert LABEL not in FEATURES

    # STEP 2: Prepare the planet plausibility model.
    # Only training data is used to fit preprocessing.
    X_train = get_X(train)
    y_train = train["is_planet"]

    if y_train.nunique() < 2:
        raise ValueError("Training requires both classes.")

    model = make_pipeline(
        SimpleImputer(
            strategy="median",
            keep_empty_features=True
        ),
        RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        )
    )

    print("Training Random Forest plausibility model...")
    model.fit(X_train, y_train)

    if unresolved.empty:
        print("No unresolved candidates found.")
        return

    # STEP 3: Estimate planet plausibility.
    X_unresolved = get_X(unresolved)

    unresolved["plausibility"] = model.predict_proba(
        X_unresolved
    )[:, 1]

    # STEP 4: Calculate preliminary habitability value.
    print("Calculating Earth-similarity scores...")

    unresolved["habitability_value"] = (
        habitability_score(unresolved)
    )

    # Candidates lacking either measurement remain unscored.
    # Do not silently treat missing habitability as zero.
    candidates = unresolved.dropna(
        subset=["habitability_value"]
    ).copy()

    print(f"Unresolved candidates: {len(unresolved)}")
    print(f"Candidates with habitability inputs: {len(candidates)}")

    if candidates.empty:
        print("No candidates have sufficient habitability data.")
        return

    # STEP 5: Compare two ranking strategies.

    # Strategy A: Product of plausibility and habitability.
    candidates["product_score"] = (
        candidates["plausibility"]
        * candidates["habitability_value"]
    )

    # Strategy B: Equal-weighted combination.
    candidates["weighted_score"] = (
        0.5 * candidates["plausibility"]
        + 0.5 * candidates["habitability_value"]
    )

    # STEP 6: Rank unresolved candidates.
    ranking_a = candidates.sort_values(
        ["product_score", "toidisplay"],
        ascending=[False, True]
    ).copy()

    ranking_b = candidates.sort_values(
        ["weighted_score", "toidisplay"],
        ascending=[False, True]
    ).copy()

    # STEP 7: Apply the telescope observation budget.
    # Prototype assumption: one candidate uses one slot.
    shortlist_a = ranking_a.head(args.budget).copy()
    shortlist_b = ranking_b.head(args.budget).copy()

    shortlist_a.insert(
        0, "rank", range(1, len(shortlist_a) + 1)
    )

    shortlist_b.insert(
        0, "rank", range(1, len(shortlist_b) + 1)
    )

    # STEP 8: Save both ranking strategies.
    OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "predictor_one"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    columns = [
        "rank",
        "toidisplay",
        "pl_rade",
        "pl_insol",
        "plausibility",
        "habitability_value",
        "product_score",
        "weighted_score"
    ]

    shortlist_a[columns].to_csv(
        OUTPUT_DIR / "ranking_product.csv",
        index=False
    )

    shortlist_b[columns].to_csv(
        OUTPUT_DIR / "ranking_weighted.csv",
        index=False
    )

    # Save the full list for further analysis.
    candidates.to_csv(
        OUTPUT_DIR / "all_scored_candidates.csv",
        index=False
    )

    print("\n========== PRODUCT RANKING ==========")
    print(shortlist_a[columns].round(4).to_string(index=False))

    print("\n========== WEIGHTED RANKING ==========")
    print(shortlist_b[columns].round(4).to_string(index=False))

    print("\nObservation budget:", args.budget, "slots")
    print("Assumption: one observation slot per candidate.")

    print("\nSaved:")
    print("outputs/predictor_one/ranking_product.csv")
    print("outputs/predictor_one/ranking_weighted.csv")
    print("outputs/predictor_one/all_scored_candidates.csv")


if __name__ == "__main__":
    main()
