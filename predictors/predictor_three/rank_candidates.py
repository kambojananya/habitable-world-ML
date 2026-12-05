#!/usr/bin/env python3
"""
Habitable-world-ML: Predictor three, Kopparapu ranking + HWC validation

Kopparapu framework:
    priority = plausibility x habitable-zone score
where plausibility is the stacked probability (random forest + CNN) from
train_stack.py, and the habitable-zone score (habitable_zone.py) uses
Kopparapu et al. stellar-flux boundaries times an Earth-radius similarity
factor.

Steps:
  1. Score the unresolved TOIs and keep the top candidates for the
     observation budget.
  2. VALIDATE against the Habitable Worlds Catalog. The catalog is never used
     for training. Known potentially habitable planets that are also TOIs are
     located in the out-of-sample predictions (training out-of-fold + validation
     period) and we check where the pipeline ranks them.

Run after train_stack.py:
    python3 predictors/predictor_three/rank_candidates.py --budget 10
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from get_hwc import load_hwc, match_to_toi  # noqa: E402
from habitable_zone import classify_habitable_zone  # noqa: E402

OUT_DIR = ROOT / "outputs" / "predictor_three"
FIG_DIR = OUT_DIR / "figures"

# Bar colour per habitable-zone category, text and grid colours.
HZ_COLORS = {"conservative": "#257de0", "optimistic": "#f47230"}
OTHER_COLOR = "#9c9c9c"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e5e5e5"

SHOW = ["rank", "toidisplay", "pl_rade", "pl_insol", "st_teff", "hz_category",
        "p_rf", "p_cnn", "p_stack", "hz_score", "priority"]


def add_priority(frame):
    """Kopparapu habitable-zone score and the final priority."""
    scored = classify_habitable_zone(frame)
    scored["priority"] = scored["p_stack"] * scored["hz_score"]
    return scored


def read_predictions(name):
    path = OUT_DIR / name
    if not path.exists():
        sys.exit(f"error: {path} not found. Run train_stack.py first.")
    return pd.read_csv(path)


def plot_top_candidates(shortlist, path):
    """Horizontal bar chart of the shortlist, rank 1 at the top."""
    n = len(shortlist)
    fig, ax = plt.subplots(figsize=(9, 0.45 * n + 1.6))

    y = range(n)
    colors = [HZ_COLORS.get(c, OTHER_COLOR) for c in shortlist["hz_category"]]
    ax.barh(y, shortlist["priority"], height=0.6, color=colors, zorder=2)
    ax.invert_yaxis()  # rank 1 at the top

    ax.set_yticks(list(y))
    ax.set_yticklabels([f"{r}.  {name}" for r, name in
                        zip(shortlist["rank"], shortlist["toidisplay"])],
                       color=TEXT, fontsize=10)

    # Value at the end of each bar.
    pad = shortlist["priority"].max() * 0.01
    for i, value in enumerate(shortlist["priority"]):
        ax.text(value + pad, i, f"{value:.3f}", va="center",
                color=TEXT, fontsize=9)

    ax.set_xlim(0, shortlist["priority"].max() * 1.12)
    ax.set_xlabel("Priority = planet probability (p_stack) × habitable-zone score",
                  color=TEXT_MUTED, fontsize=10)
    ax.set_title(f"Predictor three: top {n} unresolved TOI candidates",
                 color=TEXT, fontsize=13, fontweight="bold", loc="left")

    ax.grid(axis="x", color=GRID, linewidth=1, zorder=0)
    ax.tick_params(axis="x", colors=TEXT_MUTED, labelsize=9)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)

    shown = [c for c in HZ_COLORS if c in set(shortlist["hz_category"])]
    if shown:
        ax.legend(handles=[Patch(color=HZ_COLORS[c], label=f"{c} habitable zone")
                           for c in shown],
                  loc="lower right", frameon=False, fontsize=9, labelcolor=TEXT)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def hwc_check(oos):
    """Where does the pipeline rank known habitable planets that are TOIs?"""
    oos = oos.dropna(subset=["priority"]).copy()
    oos["priority_percentile"] = oos["priority"].rank(pct=True) * 100
    oos["rank_in_oos"] = oos["priority"].rank(ascending=False, method="min").astype(int)

    hwc = load_hwc()
    pairs = match_to_toi(hwc, oos)
    if pairs.empty:
        return pd.DataFrame(), len(oos)

    rows = []
    for _, pair in pairs.iterrows():
        planet, hit = hwc.loc[pair["hwc_index"]], oos.loc[pair["toi_index"]]
        rows.append({
            "hwc_name": planet["name"],
            "hwc_habitable": planet["hwc_habitable"],     # 1 conservative, 2 optimistic
            "toi": hit["toi"],
            "split": hit["split"],
            "tfopwg_disp": hit["tfopwg_disp"],
            "p_stack": hit["p_stack"],
            "hz_category": hit["hz_category"],
            "priority": hit["priority"],
            "priority_percentile": hit["priority_percentile"],
            "rank_in_oos": hit["rank_in_oos"],
        })
    return pd.DataFrame(rows), len(oos)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--budget", type=int, default=10,
                   help="number of available observation slots")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.budget < 1:
        sys.exit("error: --budget must be at least 1")

    unresolved = add_priority(read_predictions("unresolved_predictions.csv"))
    oos = add_priority(read_predictions("oos_predictions.csv"))

    # STEP 1: rank the unresolved pool. Candidates whose habitable-zone score
    # cannot be computed (missing radius, flux or stellar temperature) stay out.
    eligible = unresolved.dropna(subset=["priority"]).copy()
    print(f"\nUnresolved candidates: {len(unresolved)}")
    print(f"With a habitable-zone score: {len(eligible)}")
    print(unresolved["hz_category"].value_counts().to_string())

    ranking = eligible.sort_values(["priority", "toidisplay"], ascending=[False, True])
    shortlist = ranking.head(args.budget).copy()
    shortlist.insert(0, "rank", range(1, len(shortlist) + 1))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shortlist[[c for c in SHOW if c in shortlist.columns]].to_csv(
        OUT_DIR / "ranking_stacked.csv", index=False)
    ranking.to_csv(OUT_DIR / "all_scored_unresolved.csv", index=False)
    plot_top_candidates(shortlist, FIG_DIR / "top_candidates.png")

    print(f"\n========== TOP {args.budget} (stacked plausibility x Kopparapu) ==========")
    print(shortlist[[c for c in SHOW if c in shortlist.columns]]
          .round(4).to_string(index=False))

    # STEP 2: HWC validation (validation only, nothing is trained on it).
    print("\n========== HWC VALIDATION ==========")
    try:
        matches, n_oos = hwc_check(oos)
    except (RuntimeError, ValueError) as err:
        print(f"Skipped: {err}")
        matches = None

    if matches is not None:
        if matches.empty:
            print("No catalog planets matched the out-of-sample TOIs.")
        else:
            habitable = matches[matches["hwc_habitable"] > 0]
            print(f"Out-of-sample TOIs scored: {n_oos}")
            print(f"Catalog planets matched to them: {len(matches)}, "
                  f"of which potentially habitable: {len(habitable)}")
            if not habitable.empty:
                print(habitable.round(3).to_string(index=False))
                print(f"\nMedian priority percentile of the habitable ones: "
                      f"{habitable['priority_percentile'].median():.1f}")
                print(f"In the top 10% by priority: "
                      f"{int((habitable['priority_percentile'] >= 90).sum())} "
                      f"of {len(habitable)}")
            matches.to_csv(OUT_DIR / "hwc_validation_stacked.csv", index=False)
            print("\nCaution: only a handful of catalog planets are TESS candidates, "
                  "so this is a sanity check, not a statistic.")

    print("\nSaved to outputs/predictor_three/: ranking_stacked.csv, "
          "all_scored_unresolved.csv, hwc_validation_stacked.csv, "
          "figures/top_candidates.png")
    print("\nWARNING: habitable-zone membership does not prove habitability. "
          "One observation slot per candidate is assumed.")


if __name__ == "__main__":
    main()