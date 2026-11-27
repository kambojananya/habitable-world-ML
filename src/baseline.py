#!/usr/bin/env python3
"""Naive baseline: end-to-end run of the pipeline.

The baseline is deliberately dumb so every later model has a floor to beat:
  * plausibility: always predict the most common class in the training set
  * shortlist: a random sample of the unresolved pool (a constant score
    cannot rank anything)

Steps: load TOI -> split -> impute -> fit majority class -> score on the
validation slice -> print a random shortlist from the unresolved pool.

Usage (from the repo root):  python3 src/baseline.py [--refresh] [--top N]
"""
import argparse

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

import pandas as pd 

# To handle operating system dependent functionality
import os 

# To interact with the interpreter
import sys

# Pandas for data analysis and manipulation 
import pandas as pd 

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))


import prepare_toi as data
import get_features as features


def report(name, y_true, y_pred, y_score):
    """Print the metrics we care about for one model."""
    print(f"{name:<28} precision={precision_score(y_true, y_pred, zero_division=0):.3f} "
          f"recall={recall_score(y_true, y_pred, zero_division=0):.3f} "
          f"f1={f1_score(y_true, y_pred, zero_division=0):.3f} "
          f"PR-AUC={average_precision_score(y_true, y_score):.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="re-download the TOI table")
    parser.add_argument("--top", type=int, default=20, help="shortlist length")
    parser.add_argument("--cutoff", default=data.DEFAULT_CUTOFF)
    parser.add_argument("--val-start", default=data.DEFAULT_VAL_START)
    args = parser.parse_args()

    cutoff = pd.Timestamp(args.cutoff)
    val_start = pd.Timestamp(args.val_start)

    df = data.fetch_toi(refresh=args.refresh)
    parts = data.split_toi(df, cutoff, val_start)
    train, val = parts["train"], parts["val"]
    unresolved, post = parts["unresolved"], parts["post_cutoff"]

    # --- sanity checks on the rules from the handout ---
    assert train["toi_created"].max() < cutoff
    assert val["toi_created"].max() < cutoff
    assert unresolved["toi_created"].max()  < cutoff
    assert features.LABEL not in features.FEATURES

    print(f"total rows           {len(df)}")
    print(f"train (labeled)      {len(train)}  planets: {train['is_planet'].mean():.1%}")
    print(f"val (labeled)        {len(val)}  planets: {val['is_planet'].mean():.1%}")
    print(f"unresolved pool      {len(unresolved)}")
    print(f"post-cutoff (unused) {len(post)}\n")

    # --- preprocessing, fit on train only ---
    # The majority class model ignores the features, but the preprocessing is
    # run here anyway so the whole pipeline is exercised end to end.
    medians = features.fit_medians(features.get_X(train))
    X_train = features.impute(features.get_X(train), medians)
    X_val = features.impute(features.get_X(val), medians)
    y_train, y_val = train["is_planet"], val["is_planet"]

    # --- naive baseline: always predict the majority class ---
    # With the training data this is the "planet" or "not planet" label that
    # appears most often. The score is a constant, so PR-AUC ends up equal to
    # the share of planets in the validation set.
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    report("majority class", y_val, dummy.predict(X_val), np.zeros(len(y_val)))

    # --- shortlist from the unresolved pool ---
    # Every candidate gets the same plausibility (the training planet rate), so
    # there is nothing to sort by. The naive ranking is a random sample, with a
    # fixed seed so the same list comes out every run.
    plausibility = y_train.mean()
    shortlist = unresolved.sample(n=args.top, random_state=42).copy()
    shortlist["plausibility"] = plausibility
    print(f"\nRandom shortlist of {args.top} unresolved candidates "
          f"(every candidate scores {plausibility:.3f}, the order is arbitrary):")
    print(shortlist[["toidisplay", "tfopwg_disp", "pl_rade", "pl_orbper", "plausibility"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
