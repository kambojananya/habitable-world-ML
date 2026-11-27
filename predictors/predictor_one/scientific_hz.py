
"""
Habitable-world-ML: Scientific Habitable-Zone Ranking

Author: Victor

Uses Kopparapu et al. (2014) stellar flux boundaries.

Compares:
1. Original Earth-similarity habitability score.
2. New star-dependent habitable-zone score.

The final ranking combines the chosen Random Forest
plausibility predictor with habitability value.

References:
Kopparapu et al. (2014), ApJL 787, L29.
NASA Exoplanet Archive TOI table.

IMPORTANT:
Habitable-zone membership does not prove habitability.
The scoring weights below are project assumptions.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import data
import features
from predictors.predictor_one.habitability import habitability_score
from predictors.predictor_one.train_models import create_models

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
from habitability import habitability_score
from train_models import create_models


CUTOFF = pd.Timestamp(DEFAULT_CUTOFF)
VAL_START = pd.Timestamp(DEFAULT_VAL_START)


# Published Kopparapu 2014 coefficients for 1 Earth-mass.
# Order: S_sun, a, b, c, d
HZ_COEFFICIENTS = {
    "recent_venus": (
        1.776, 2.136e-4, 2.533e-8,
        -1.332e-11, -3.097e-15
    ),
    "runaway_greenhouse": (
        1.107, 1.332e-4, 1.580e-8,
        -8.308e-12, -1.931e-15
    ),
    "maximum_greenhouse": (
        0.356, 6.171e-5, 1.698e-9,
        -3.198e-12, -5.575e-16
    ),
    "early_mars": (
        0.320, 5.547e-5, 1.526e-9,
        -2.874e-12, -5.011e-16
    ),
}


def effective_flux(teff, boundary):
    """Calculate stellar flux at a habitable-zone boundary."""

    s, a, b, c, d = HZ_COEFFICIENTS[boundary]

    # Stellar temperature relative to the Sun.
    t = teff - 5780.0

    return (
        s + a*t + b*t**2 + c*t**3 + d*t**4
    )


def score_habitable_zone(df):
    """Classify candidates using star-dependent HZ boundaries.

    Output:
        conservative: within conservative HZ
        optimistic: within optimistic HZ only
        outside: outside both zones
        unknown: insufficient or unsupported input data

    Project-defined value:
        conservative = 1.0
        optimistic = 0.5
        outside = 0.0

    Multiply by an Earth-radius similarity factor.
    These values are NOT probabilities of habitability.
    """

    result = df.copy()

    teff = pd.to_numeric(
        result["st_teff"], errors="coerce"
    )

    insol = pd.to_numeric(
        result["pl_insol"], errors="coerce"
    )

    radius = pd.to_numeric(
        result["pl_rade"], errors="coerce"
    )

    # Kopparapu's polynomial is supported over this
    # effective temperature interval.
    valid = (
        teff.between(2600, 7200)
        & np.isfinite(insol)
        & (insol > 0)
        & np.isfinite(radius)
        & (radius > 0)
    )

    # Calculate the four stellar-flux limits.
    recent_venus = effective_flux(teff, "recent_venus")
    runaway = effective_flux(teff, "runaway_greenhouse")
    maximum = effective_flux(teff, "maximum_greenhouse")
    early_mars = effective_flux(teff, "early_mars")

    # Higher stellar flux means a hotter orbit.
    conservative = (
        valid
        & (insol >= maximum)
        & (insol <= runaway)
    )

    optimistic = (
        valid
        & (insol >= early_mars)
        & (insol <= recent_venus)
    )

    # Give each candidate an interpretable category.
    result["hz_category"] = "unknown"

    result.loc[valid, "hz_category"] = "outside"

    result.loc[
        optimistic, "hz_category"
    ] = "optimistic"

    result.loc[
        conservative, "hz_category"
    ] = "conservative"

    # Assign a project-defined score to each category.
    category_value = np.select(
        [conservative, optimistic],
        [1.0, 0.5],
        default=0.0
    )

    # Radius similarity penalizes larger/smaller planets.
    # This is a heuristic, NOT part of Kopparapu's model.
    radius_similarity = np.exp(
        -np.abs(np.log(radius.where(valid)))
    )

    result["scientific_hz_score"] = (
        category_value * radius_similarity
    )

    # Keep unavailable scores separate from zero scores.
    result.loc[
        ~valid, "scientific_hz_score"
    ] = np.nan

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--budget", type=int, default=10
    )

    args = parser.parse_args()

    if args.budget < 1:
        parser.error("Budget must be at least 1")

    print("\nLoading NASA TESS data...")

    df = fetch_toi()
    parts = split_toi(df, CUTOFF, VAL_START)

    train = parts["train"]
    unresolved = parts["unresolved"].copy()

    assert LABEL not in FEATURES
    assert (train["toi_created"] < CUTOFF).all()

    # STEP 1: Train selected Random Forest plausibility model.
    print("Training Random Forest...")

    model = create_models()["Random Forest"]

    model.fit(
        features.get_X(train),
        train["is_planet"]
    )

    # STEP 2: Score the unresolved candidates.
    unresolved["plausibility"] = (
        model.predict_proba(
            features.get_X(unresolved)
        )[:, 1]
    )

    # STEP 3: Run the original Earth-similarity metric.
    unresolved["old_habitability"] = (
        habitability_score(unresolved)
    )

    # STEP 4: Run the new Kopparapu-based method.
    scored = score_habitable_zone(unresolved)

    # STEP 5: Combine plausibility with both habitability scores.
    scored["old_priority"] = (
        scored["plausibility"]
        * scored["old_habitability"]
    )

    scored["new_priority"] = (
        scored["plausibility"]
        * scored["scientific_hz_score"]
    )

    # STEP 6: Compare rankings on the SAME eligible pool.
    # This prevents missing values from biasing comparisons.
    eligible = scored.dropna(
        subset=[
            "old_priority",
            "new_priority"
        ]
    ).copy()

    old_rank = eligible.sort_values(
        ["old_priority", "toidisplay"],
        ascending=[False, True]
    ).head(args.budget).copy()

    new_rank = eligible.sort_values(
        ["new_priority", "toidisplay"],
        ascending=[False, True]
    ).head(args.budget).copy()

    old_rank.insert(
        0, "rank", range(1, len(old_rank) + 1)
    )

    new_rank.insert(
        0, "rank", range(1, len(new_rank) + 1)
    )

    # STEP 7: Measure shortlist agreement.
    old_ids = set(old_rank["toidisplay"])
    new_ids = set(new_rank["toidisplay"])

    overlap = len(old_ids & new_ids)

    # STEP 8: Save outputs.
    output = Path(__file__).resolve().parents[2] / "outputs"
    output.mkdir(exist_ok=True)

    columns = [
        "rank",
        "toidisplay",
        "pl_rade",
        "pl_insol",
        "st_teff",
        "hz_category",
        "plausibility",
        "old_habitability",
        "scientific_hz_score",
        "old_priority",
        "new_priority",
    ]

    old_rank[columns].to_csv(
        output / "old_hz_ranking.csv",
        index=False
    )

    new_rank[columns].to_csv(
        output / "scientific_hz_ranking.csv",
        index=False
    )

    scored.to_csv(
        output / "scientific_hz_all_candidates.csv",
        index=False
    )

    print("\n========== HABITABLE-ZONE CATEGORIES ==========")

    print(
        scored["hz_category"]
        .value_counts()
        .to_string()
    )

    print("\n========== NEW SCIENTIFIC RANKING ==========")

    print(
        new_rank[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n========== RANKING COMPARISON ==========")
    print(f"Observation slots: {args.budget}")
    print(f"Eligible candidates: {len(eligible)}")
    print(f"Common shortlisted candidates: {overlap}")

    print("\nSaved:")
    print("outputs/old_hz_ranking.csv")
    print("outputs/scientific_hz_ranking.csv")
    print("outputs/scientific_hz_all_candidates.csv")

    print(
        "\nWARNING: This is a preliminary HZ-based "
        "priority metric, not proof of habitability. "
        "One observation slot per candidate is assumed."
    )


if __name__ == "__main__":
    main()
