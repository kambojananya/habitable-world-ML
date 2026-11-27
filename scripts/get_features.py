#!/usr/bin/env python3
"""Feature selection for the plausibility models.

Only measured values are used. Two kinds of columns are deliberately left out:
  * tfopwg_disp (the label) and anything derived from it
  * the *err1/err2/lim/symerr columns, because whether a row has refined
    uncertainties can depend on how far along its vetting got, which could
    leak the outcome indirectly
Identifiers and sky position (tid, toi, ra, dec) are also left out, they say
nothing about whether a signal is a planet.


This script loads the TOI table, splits it (see prepare_toi.py), reports the missing values in each feature,
fill them with training medians, and saves the feature matrices. 

"""
# For data visualization and manipulation
import pandas as pd

# To handle operating system dependent functionality
import os 

# To interact with the interpreter
import sys

# To add arguments to the script
import argparse

# Import some variables and functions from the prepare_toi.py script 
from prepare_toi import (
    DEFAULT_DATA_DIR,
    DEFAULT_CUTOFF,
    DEFAULT_VAL_START,
    fetch_toi,
    split_toi,
)

FEATURES = [
    "pl_orbper",    # orbital period (days)
    "pl_trandurh",  # transit duration (hours)
    "pl_trandep",   # transit depth (ppm)
    "pl_rade",      # planet radius (Earth radii)
    "pl_insol",     # insolation flux (Earth = 1)
    "pl_eqt",       # equilibrium temperature (K)
    "st_teff",      # star effective temperature (K)
    "st_rad",       # star radius (solar radii)
    "st_logg",      # star surface gravity
    "st_tmag",      # TESS magnitude (star brightness)
    "st_dist",      # distance to star (pc)
]

LABEL = "tfopwg_disp"


def get_X(df):
    """Return the feature matrix for df, refusing to run if the label sneaks in."""
    assert LABEL not in FEATURES, "label used as a feature"
    return df[FEATURES].copy()


def fit_medians(train_X):
    """Median of each column on the training rows only (used for imputing)."""
    return train_X.median()


def impute(X, medians):
    """Fill missing values with the training medians.

    The medians always come from the training set so nothing from the
    validation or unresolved rows influences preprocessing.
    """
    return X.fillna(medians)

def missing_report(raw_X):
    """Table with the number and share of missing values per feature, per split"""
    rows = {}
    for name, X, in raw_X.items():
        rows[f"{name}_missing"] = X.isna().sum()
        rows[f"{name}_percent"] = (X.isna().mean() *100).round(1)

    return pd.DataFrame(rows)


def row_missing_report(raw_X):
    """
    How many features are empty per row

    Returns (distribution, summary), where distribution shows one line per "number of empty features" (0 .. len(FEATURES)),
    with the number and percentage of rows for each split. Finally, summary shows an
    average % of empty features per row, and the % of rows
    that have at least one empty feature
    """

    dist={}

    summary={}

    n_feat = len(FEATURES)

    levels = range(n_feat + 1)

    for name, X in raw_X.items():
        n_empty = X.isna().sum(axis=1)
        counts = n_empty.value_counts().reindex(levels, fill_value=0)

        dist[f"{name}_rows"] = counts
        dist[f"{name}_percent"] = (counts/len(X) * 100).round(1)

        summary[name] = {
            "avg_percent_empty_per_row": round(n_empty.mean() / n_feat * 100, 1),
            "percent_rows_with_any_empty": round((n_empty>0).mean() * 100, 1),
        }

    distribution = pd.DataFrame(dist)

    distribution.index.name = "empty features"

    return distribution, pd.DataFrame(summary).T

def parse_args(argv=None):
    """Creation of arguments that can be used for this script"""
    p = argparse.ArgumentParser(description=__doc__,
                                               formatter_class=argparse.RawDescriptionHelpFormatter)

    p.add_argument("--refresh", action="store_true", 
                   help="re-downloads the TOI even when is cached")

    p.add_argument("--data-dir", default = DEFAULT_DATA_DIR, 
                   help= "where the raw snapshot is stored")

    p.add_argument("--out-dir", default=None, 
                   help="where to write the features (default: <data-dir>/features)")

    p.add_argument("--cutoff", default = DEFAULT_CUTOFF, 
                   help=f"Only use rows created before this date (default = {DEFAULT_CUTOFF})")

    p.add_argument("--val-start", default = DEFAULT_VAL_START, 
                   help=f"Use data after this date for validation (default = {DEFAULT_VAL_START})")

    p.add_argument("--report-only", action="store_true", 
                   help="Print the missing-value report and stops, do not save")

    return p.parse_args(argv)

def main(argv=None):
    args= parse_args(argv)
    cutoff = pd.Timestamp(args.cutoff)
    val_start = pd.Timestamp(args.val_start)

    if val_start >= cutoff:
        sys.exit("error: --val-start has to be earlier than --cutoff")

    df = fetch_toi(args.data_dir, refresh=args.refresh)

    splits = split_toi(df, cutoff, val_start)

    raw_X = {name:get_X(splits[name]) for name in ("train", "val", "unresolved")}

    print("\nMissing Values per feature:")
    print(missing_report(raw_X).to_string())

    distribution, row_summary = row_missing_report(raw_X)

    print(f"\nEmpty features per row (out of {len(FEATURES)}, share of rows)")
    print(distribution.to_string())

    print("\nPer-row summary:")
    print(row_summary.to_string())

    # medians come from the training rows only
    medians = fit_medians(raw_X["train"])
    print("\nTraining medians used for imputing:")
    print(medians.round(3).to_string())

    # Get the missing values
    all_missing = [c for c, m in medians.items() if pd.isna(m)]
    
    # If they are missing then there is no training values
    if all_missing:
        sys.exit(f"error: no training values at all for: {', '.join(all_missing)}")

    # If user entered the report only argument, then end program here
    if args.report_only:
        return

    #Otherwise save the features into and csv files. 
    out_dir = args.out_dir or os.path.join(args.data_dir, "features")
    os.makedirs(out_dir, exist_ok=True)
 
    for name, X in raw_X.items():
        impute(X, medians).to_csv(os.path.join(out_dir, f"X_{name}.csv"), index_label="row")
    for name in ("train", "val"):
        splits[name]["is_planet"].to_csv(os.path.join(out_dir, f"y_{name}.csv"), index_label="row")
    medians.to_csv(os.path.join(out_dir, "train_medians.csv"), header=["median"], index_label="feature")
 
    print(f"\nSaved features to {os.path.abspath(out_dir)}")
 
 
if __name__ == "__main__":
    main()