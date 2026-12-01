#!/usr/bin/env python3
"""
Habitable-world-ML: Habitability score validation against the HWC

Purpose:
    Check our two habitability heuristics against the Habitable Worlds
    Catalog (PHL), WITHOUT training anything on it.

    1. Kopparapu habitable-zone category and score (habitable_zone.py)
    2. Radius + insolation Earth-similarity score (habitable_zone.py)

What it reports:
    * how well our HZ category agrees with the catalog's own HZ flags
    * how highly our scores rank the catalog's "potentially habitable" planets
    * how our score correlates with the catalog's Earth Similarity Index (ESI)
    * (optional) which catalog planets are TOIs and what their TFOPWG
      disposition is in the TOI table

The HWC is only used as an external reference. Its habitability labels are
derived from radius / flux / temperature rules, so a model trained on them
would mostly relearn those rules.

Setup:
    The catalog is read through scripts/get_hwc.py (cached in data/hwc.csv).

Run from the project root:
    python3 predictors/predictor_three/hwc_validation.py
    python3 predictors/predictor_three/hwc_validation.py --toi   # also cross-match TOIs
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]

# The shared modules live in <root>/scripts.
sys.path.insert(0, str(ROOT / "scripts"))

from get_hwc import load_hwc, match_to_toi
from habitable_zone import classify_habitable_zone, earth_similarity

OUTPUTS = ROOT / "outputs" / "predictor_three"

def score_catalog(df):
    """Apply the same scoring used on the TOI candidates."""
    scored = classify_habitable_zone(df)
    scored["earth_similarity"] = earth_similarity(scored)
    return scored


def hz_agreement(scored):
    """Compare our HZ category with the catalog's own HZ flags."""
    ours = scored[scored["hz_category"] != "unknown"].copy()

    # Our "optimistic" category excludes the conservative zone,
    # the catalog's optimistic flag includes it, so merge ours for comparison.
    ours["ours_con"] = (ours["hz_category"] == "conservative").astype(int)
    ours["ours_opt"] = ours["hz_category"].isin(
        ["conservative", "optimistic"]
    ).astype(int)

    rows = []
    for label, ours_col, hwc_col in [
        ("conservative HZ", "ours_con", "hwc_con"),
        ("optimistic HZ (incl. conservative)", "ours_opt", "hwc_opt"),
    ]:
        tp = int(((ours[ours_col] == 1) & (ours[hwc_col] == 1)).sum())
        fp = int(((ours[ours_col] == 1) & (ours[hwc_col] == 0)).sum())
        fn = int(((ours[ours_col] == 0) & (ours[hwc_col] == 1)).sum())
        tn = int(((ours[ours_col] == 0) & (ours[hwc_col] == 0)).sum())
        rows.append({
            "zone": label,
            "planets_compared": len(ours),
            "both_in_zone": tp,
            "only_ours": fp,
            "only_hwc": fn,
            "both_outside": tn,
            "agreement_pct": round(100 * (tp + tn) / len(ours), 2),
        })
    return pd.DataFrame(rows)


def ranking_check(scored):
    """How highly do our scores rank the catalog's habitable planets?"""
    rows = []
    for score_col in ["hz_score", "earth_similarity"]:
        valid = scored.dropna(subset=[score_col]).copy()
        y = (valid["hwc_habitable"] > 0).astype(int)

        if y.nunique() < 2:
            continue

        # Percentile of each catalog-habitable planet among all scored planets
        # (100 = highest score).
        pct = valid[score_col].rank(pct=True) * 100
        habitable_pct = pct[y == 1]

        rows.append({
            "score": score_col,
            "planets_scored": len(valid),
            "hwc_habitable": int(y.sum()),
            "roc_auc": round(roc_auc_score(y, valid[score_col]), 3),
            "median_percentile_of_habitable": round(habitable_pct.median(), 1),
            "habitable_in_top_5pct": int((habitable_pct >= 95).sum()),
        })
    return pd.DataFrame(rows)


def esi_correlation(scored):
    """Rank correlation between our score and the catalog's ESI."""
    rows = []
    for score_col in ["hz_score", "earth_similarity"]:
        valid = scored.dropna(subset=[score_col, "hwc_esi"])
        if len(valid) < 10:
            continue
        rho = spearmanr(valid[score_col], valid["hwc_esi"])[0]
        rows.append({
            "score": score_col,
            "planets": len(valid),
            "spearman_vs_esi": round(float(rho), 3),
        })
    return pd.DataFrame(rows)


def toi_matches(scored, toi):
    """Catalog planets that are also rows of the TOI table, with their disposition."""
    pairs = match_to_toi(scored, toi)
    rows = []
    for _, pair in pairs.iterrows():
        planet = scored.loc[pair["hwc_index"]]
        hit = toi.loc[pair["toi_index"]]
        rows.append({
            "hwc_name": planet["name"],
            "toi": hit["toi"],
            "tfopwg_disp": hit["tfopwg_disp"],
            "toi_created": hit["toi_created"],
            "hwc_habitable": planet["hwc_habitable"],
            "hz_score": planet["hz_score"],
            "earth_similarity": planet["earth_similarity"],
        })
    return pd.DataFrame(rows)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--refresh", action="store_true",
                   help="download the HWC again (needs --url or HWC_URL)")
    p.add_argument("--url", default=None,
                   help="direct link to the HWC csv or zip")
    p.add_argument("--toi", action="store_true",
                   help="also cross-match catalog TOIs with the TOI table")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    kwargs = {"url": args.url} if args.url else {}
    try:
        df = load_hwc(refresh=args.refresh, **kwargs)
    except (RuntimeError, ValueError) as err:
        sys.exit(f"error: {err}")

    print(f"Catalog planets: {len(df)}")
    print(f"Catalog 'potentially habitable' (conservative + optimistic): "
          f"{int((df['hwc_habitable'] > 0).sum())}")

    scored = score_catalog(df)

    n_scored = int(scored["hz_score"].notna().sum())
    print(f"Planets with radius, flux and stellar temperature: {n_scored}")

    agreement = hz_agreement(scored)
    ranking = ranking_check(scored)
    esi = esi_correlation(scored)

    print("\n========== HZ CATEGORY VS CATALOG FLAGS ==========")
    print(agreement.to_string(index=False))

    print("\n========== RANKING OF CATALOG-HABITABLE PLANETS ==========")
    print(ranking.to_string(index=False))

    print("\n========== CORRELATION WITH CATALOG ESI ==========")
    print(esi.to_string(index=False))

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    scored.to_csv(OUTPUTS / "hwc_scored.csv", index=False)
    agreement.to_csv(OUTPUTS / "hwc_hz_agreement.csv", index=False)
    ranking.to_csv(OUTPUTS / "hwc_ranking_check.csv", index=False)
    esi.to_csv(OUTPUTS / "hwc_esi_correlation.csv", index=False)
    saved = ["hwc_scored.csv", "hwc_hz_agreement.csv",
             "hwc_ranking_check.csv", "hwc_esi_correlation.csv"]

    if args.toi:
        from prepare_toi import fetch_toi

        matches = toi_matches(scored, fetch_toi())
        n_toi_named = int(scored["name"].astype(str).str.startswith("TOI-").sum())
        print("\n========== CATALOG PLANETS THAT ARE TOIs ==========")
        print(f"TOI-named catalog planets: {n_toi_named}, "
              f"matched to the TOI table: {len(matches)}")
        if not matches.empty:
            print(matches.round({"hz_score": 3,
                                 "earth_similarity": 3}).to_string(index=False))
            print("\nTFOPWG dispositions of matched planets:")
            print(matches["tfopwg_disp"].value_counts().to_string())
        matches.to_csv(OUTPUTS / "hwc_toi_matches.csv", index=False)
        saved.append("hwc_toi_matches.csv")

    print("\nSaved:")
    for name in saved:
        print(f"outputs/predictor_three/{name}")

    print("\nNote: the catalog's habitable flags come from radius/flux/"
          "temperature rules, so agreement checks our implementation; "
          "it is not independent proof of habitability.")


if __name__ == "__main__":
    main()