
"""
Habitable-world-ML: Results Visualization

Author: Victor

Creates presentation-ready figures showing:
1. Comparison of all four ML predictors.
2. Planet radius, insolation, and habitability value.
3. The 10 highest-ranked candidate planets.
4. Differences between two ranking strategies.

Run from the project root:
    python3 src/visualize.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without opening a window.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Directory containing results from the previous scripts.
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "predictor_one"
FIGURES = OUTPUT_DIR / "figures"

# Use one consistent, presentation-friendly colour theme.
PURPLE = "#4D1434"
PURPLE_LIGHT = "#A77A98"
GRAY = "#667085"


def save_figure(filename):
    """Save a high-resolution figure for the final presentation."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(
        FIGURES / filename,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Saved: {FIGURES / filename}")


def plot_model_comparison():
    """Compare three base models and the stacking ensemble."""

    models = pd.read_csv(OUTPUT_DIR / "model_comparison.csv")
    stacking = pd.read_csv(OUTPUT_DIR / "stacking_results.csv")

    # Combine the two experiment result files.
    results = pd.concat(
        [models, stacking],
        ignore_index=True
    )

    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    names = results["Model"].tolist()

    x = np.arange(len(names))
    width = 0.19

    fig, ax = plt.subplots(figsize=(11, 6))

    colors = [
        PURPLE,
        PURPLE_LIGHT,
        "#9D9DA8",
        "#D9B5C9"
    ]

    for i, metric in enumerate(metrics):
        values = results[metric].to_numpy()

        ax.bar(
            x + (i - 1.5) * width,
            values,
            width,
            label=metric,
            color=colors[i]
        )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Validation score")
    ax.set_title(
        "Machine Learning Model Comparison",
        fontsize=15,
        fontweight="bold"
    )

    ax.legend(ncol=4, loc="upper center")
    ax.grid(axis="y", alpha=0.15)

    save_figure("model_comparison.png")


def plot_habitability():
    """Visualize radius, insolation, and Earth-similarity value."""

    df = pd.read_csv(
        OUTPUT_DIR / "all_scored_candidates.csv"
    )

    columns = [
        "pl_rade",
        "pl_insol",
        "habitability_value"
    ]

    # Remove any invalid values before logarithmic scaling.
    df = df.dropna(subset=columns)
    df = df[
        (df["pl_rade"] > 0)
        & (df["pl_insol"] > 0)
    ]

    if df.empty:
        print("No valid rows for habitability plot.")
        return

    # Limit the points drawn, not the data used for ranking.
    if len(df) > 3000:
        df = df.sample(n=3000, random_state=42)

    fig, ax = plt.subplots(figsize=(10, 6))

    scatter = ax.scatter(
        df["pl_rade"],
        df["pl_insol"],
        c=df["habitability_value"],
        cmap="magma",
        s=16,
        alpha=0.65
    )

    ax.scatter(
        [1], [1],
        marker="*",
        s=180,
        color="cyan",
        edgecolors="black",
        label="Earth reference"
    )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel("Planet radius (Earth radii)")
    ax.set_ylabel("Stellar insolation (Earth = 1)")
    ax.set_title(
        "NASA Candidate Earth-Similarity Proxy",
        fontsize=15,
        fontweight="bold"
    )

    fig.colorbar(
        scatter,
        ax=ax,
        label="Heuristic habitability value"
    )

    ax.legend()
    ax.grid(alpha=0.15)

    save_figure("habitability_scatter.png")


def plot_top_candidates():
    """Display the top candidates by product priority score."""

    df = pd.read_csv(
        OUTPUT_DIR / "ranking_product.csv"
    ).sort_values("rank")

    if df.empty:
        print("No candidates to plot.")
        return

    # Reverse order so rank 1 appears at the top.
    df = df.iloc[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.barh(
        df["toidisplay"].astype(str),
        df["product_score"],
        color=PURPLE
    )

    for bar in bars:
        score = bar.get_width()

        ax.text(
            score + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.3f}",
            va="center",
            fontsize=9
        )

    ax.set_xlim(
        0,
        max(0.1, df["product_score"].max() * 1.2)
    )

    ax.set_xlabel("Plausibility × habitability value")
    ax.set_title(
        "Top 10 Exoplanet Candidates",
        fontsize=15,
        fontweight="bold"
    )

    ax.grid(axis="x", alpha=0.15)

    save_figure("top_candidates.png")


def plot_ranking_comparison():
    """Compare candidate positions across ranking strategies."""

    product = pd.read_csv(
        OUTPUT_DIR / "ranking_product.csv"
    )

    weighted = pd.read_csv(
        OUTPUT_DIR / "ranking_weighted.csv"
    )

    product_ranks = dict(
        zip(product["toidisplay"], product["rank"])
    )

    weighted_ranks = dict(
        zip(weighted["toidisplay"], weighted["rank"])
    )

    # Include candidates appearing in either top-ten shortlist.
    candidates = list(dict.fromkeys(
        list(product_ranks) + list(weighted_ranks)
    ))

    # Position 11 means the candidate is outside that top ten.
    outside_rank = max(len(product), len(weighted)) + 1

    fig, ax = plt.subplots(
        figsize=(12, max(6, len(candidates) * 0.45))
    )

    for i, candidate in enumerate(candidates):
        a = product_ranks.get(candidate, outside_rank)
        b = weighted_ranks.get(candidate, outside_rank)

        ax.plot(
            [a, b], [i, i],
            color=PURPLE_LIGHT,
            linewidth=2,
            alpha=0.8
        )

        ax.scatter(a, i, color=PURPLE, s=55, zorder=3)
        ax.scatter(b, i, color="#D38C9D", s=55, zorder=3)

    ax.set_yticks(range(len(candidates)))
    ax.set_yticklabels(candidates)
    ax.invert_yaxis()

    ax.set_xticks(range(1, outside_rank + 1))
    ax.set_xticklabels(
        list(map(str, range(1, outside_rank)))
        + [">Top 10"]
    )

    ax.set_xlabel("Position in top-10 shortlist")
    ax.set_title(
        "Product vs Weighted Ranking",
        fontsize=15,
        fontweight="bold"
    )

    from matplotlib.lines import Line2D

    ax.legend(
        handles=[
            Line2D(
                [0], [0], marker="o", color="none",
                markerfacecolor=PURPLE,
                label="Product",
                markersize=8
            ),
            Line2D(
                [0], [0], marker="o", color="none",
                markerfacecolor="#D38C9D",
                label="Weighted",
                markersize=8
            )
        ],
        loc="lower right"
    )

    ax.grid(axis="x", alpha=0.15)

    save_figure("ranking_comparison.png")


def main():
    print("\nGenerating Habitable-world-ML visualizations...")

    plot_model_comparison()
    plot_habitability()
    plot_top_candidates()
    plot_ranking_comparison()

    print("\nAll visualization figures generated.")


if __name__ == "__main__":
    main()
