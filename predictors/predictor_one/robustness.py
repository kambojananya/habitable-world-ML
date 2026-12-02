
"""
Habitable-world-ML: Robustness and Sensitivity Analysis

Author: Victor
Branch: VictorB

Purpose:
Check how stable our exoplanet recommendations are when
observation budgets and habitability assumptions change.

Tests:
1. Observation budgets of 5, 10, and 20.
2. Different weights for optimistic habitable-zone candidates.
3. Hypothetical changes to planetary radius.
4. Comparison of old and scientific ranking strategies.

This script reuses existing saved NASA results.
It does not retrain the Random Forest model.

Run:
    python3 src/robustness.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd




# Project directories.
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "predictor_one"
FIGURES = OUTPUT_DIR / "figures"

# Experimental settings.
BUDGETS = [5, 10, 20]
OPTIMISTIC_WEIGHTS = [0.25, 0.50, 0.75]
RADIUS_MULTIPLIERS = [0.90, 1.00, 1.10]

# Original scientific HZ project assumption.
DEFAULT_OPTIMISTIC_WEIGHT = 0.50

# Use the project's purple theme.
PURPLE = "#4D1434"


def calculate_scores(df, optimistic_weight=0.50,
                     radius_multiplier=1.0):
    """Recalculate priority scores under one scenario.

    Conservative HZ candidates receive a base value of 1.
    Optimistic-only candidates receive the selected weight.
    Outside-HZ candidates receive 0.

    Radius similarity is a project-defined heuristic.
    """

    result = df.copy()

    # Calculate the modified radius.
    radius = pd.to_numeric(
        result["pl_rade"], errors="coerce"
    ) * radius_multiplier

    # Planet radius must be positive.
    if (radius <= 0).any():
        raise ValueError("Planet radius must be positive.")

    # Recalculate similarity to Earth's radius.
    radius_similarity = np.exp(
        -np.abs(np.log(radius))
    )

    # Assign weights based on scientific HZ categories.
    category_weights = {
        "conservative": 1.0,
        "optimistic": optimistic_weight,
        "outside": 0.0,
    }

    result["category_weight"] = (
        result["hz_category"].map(category_weights)
    )

    # Combine radius similarity with HZ membership.
    result["scenario_habitability"] = (
        result["category_weight"] * radius_similarity
    )

    # Calculate the final ranking score.
    result["scenario_priority"] = (
        result["plausibility"]
        * result["scenario_habitability"]
    )

    return result


def get_top_candidates(df, budget):
    """Return the highest-ranked candidates for a given budget."""

    ranked = df.sort_values(
        ["scenario_priority", "toidisplay"],
        ascending=[False, True]
    )

    return ranked.head(budget).copy()


def compare_shortlists(reference, alternative):
    """Measure agreement between two selected candidate lists."""

    reference_ids = set(reference["toidisplay"])
    alternative_ids = set(alternative["toidisplay"])

    intersection = reference_ids & alternative_ids
    union = reference_ids | alternative_ids

    overlap = len(intersection)

    # Jaccard similarity measures common / unique candidates.
    jaccard = (
        len(intersection) / len(union)
        if union else 1.0
    )

    return overlap, jaccard


def main():
    print("\nLoading previous NASA ranking results...")

    source = OUTPUT_DIR / "scientific_hz_all_candidates.csv"

    if not source.exists():
        raise FileNotFoundError(
            "Run predictors/predictor_one/scientific_hz.py first."
        )

    df = pd.read_csv(source)

    required = [
        "toidisplay",
        "pl_rade",
        "hz_category",
        "plausibility",
        "old_priority",
    ]

    for column in required:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    # Convert numeric fields and remove invalid input rows.
    for column in ["pl_rade", "plausibility", "old_priority"]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    # Only compare candidates that both approaches can score.
    df = df.dropna(subset=required).copy()

    df = df[
        (df["pl_rade"] > 0)
        & (df["plausibility"].between(0, 1))
        & df["hz_category"].isin(
            ["conservative", "optimistic", "outside"]
        )
    ].copy()

    if df.empty:
        raise ValueError("No valid candidates available.")

    print(f"Eligible candidates: {len(df)}")

    # STEP 1: Calculate the original scientific ranking.
    reference_df = calculate_scores(
        df,
        optimistic_weight=DEFAULT_OPTIMISTIC_WEIGHT,
        radius_multiplier=1.0,
    )

    summary_rows = []
    candidate_rows = []

    # STEP 2: Define all experimental scenarios.
    scenarios = [
        ("Original scientific score", 0.50, 1.00)
    ]

    # Change the optimistic HZ category weight.
    for weight in OPTIMISTIC_WEIGHTS:
        if weight != DEFAULT_OPTIMISTIC_WEIGHT:
            scenarios.append((
                f"Optimistic weight {weight:.2f}",
                weight,
                1.00
            ))

    # Change the radius by a hypothetical percentage.
    for multiplier in RADIUS_MULTIPLIERS:
        if multiplier != 1.00:
            scenarios.append((
                f"Radius {multiplier:.0%} of catalog value",
                DEFAULT_OPTIMISTIC_WEIGHT,
                multiplier
            ))

    print("\n========== ROBUSTNESS ANALYSIS ==========")

    # STEP 3: Test each observation budget.
    for budget in BUDGETS:

        print(f"\nObservation budget: {budget}")

        reference_top = get_top_candidates(
            reference_df, budget
        )

        # STEP 4: Evaluate each sensitivity scenario.
        for name, weight, multiplier in scenarios:

            scenario_df = calculate_scores(
                df,
                optimistic_weight=weight,
                radius_multiplier=multiplier,
            )

            scenario_top = get_top_candidates(
                scenario_df, budget
            )

            overlap, jaccard = compare_shortlists(
                reference_top, scenario_top
            )

            summary_rows.append({
                "Budget": budget,
                "Scenario": name,
                "Optimistic Weight": weight,
                "Radius Multiplier": multiplier,
                "Shared Candidates": overlap,
                "Reference Count": len(reference_top),
                "Scenario Count": len(scenario_top),
                "Jaccard Similarity": jaccard,
            })

            # Save the ranked candidates for each scenario.
            for rank, (_, candidate) in enumerate(
                scenario_top.iterrows(), start=1
            ):
                candidate_rows.append({
                    "Budget": budget,
                    "Scenario": name,
                    "Rank": rank,
                    "Candidate": candidate["toidisplay"],
                    "Priority Score": candidate[
                        "scenario_priority"
                    ],
                })

            print(
                f"{name:<36} "
                f"shared={overlap}/{len(reference_top)} "
                f"Jaccard={jaccard:.3f}"
            )

    # STEP 5: Compare old and scientific scores fairly.
    budget = 10

    old_top = df.sort_values(
        ["old_priority", "toidisplay"],
        ascending=[False, True]
    ).head(budget)

    new_top = get_top_candidates(reference_df, budget)

    old_overlap, old_jaccard = compare_shortlists(
        old_top, new_top
    )

    print("\n========== OLD VS SCIENTIFIC RANKING ==========")
    print(f"Shared top-10 candidates: {old_overlap}/10")
    print(f"Jaccard similarity: {old_jaccard:.3f}")

    # STEP 6: Save results.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        OUTPUT_DIR / "robustness_summary.csv",
        index=False
    )

    pd.DataFrame(candidate_rows).to_csv(
        OUTPUT_DIR / "robustness_candidates.csv",
        index=False
    )

    comparison = pd.DataFrame([{
        "Budget": budget,
        "Shared Candidates": old_overlap,
        "Jaccard Similarity": old_jaccard
    }])

    comparison.to_csv(
        OUTPUT_DIR / "ranking_method_robustness.csv",
        index=False
    )

    # STEP 7: Visualize top-10 sensitivity results.
    chart_data = summary[
        (summary["Budget"] == 10)
        & (
            summary["Scenario"]
            != "Original scientific score"
        )
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.barh(
        chart_data["Scenario"],
        chart_data["Shared Candidates"],
        color=PURPLE
    )

    ax.set_xlim(0, 10)
    ax.set_xlabel(
        "Candidates shared with original scientific top 10"
    )
    ax.set_title(
        "Sensitivity of Exoplanet Recommendations",
        fontweight="bold"
    )
    ax.grid(axis="x", alpha=0.2)

    plt.tight_layout()
    plt.savefig(
        FIGURES / "robustness_analysis.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()

    print("\nSaved:")
    print("outputs/predictor_one/robustness_summary.csv")
    print("outputs/predictor_one/robustness_candidates.csv")
    print("outputs/predictor_one/ranking_method_robustness.csv")
    print("outputs/predictor_one/figures/robustness_analysis.png")

    print(
        "\nNote: Radius changes are hypothetical stress "
        "tests, not measured uncertainty intervals."
    )


if __name__ == "__main__":
    main()
