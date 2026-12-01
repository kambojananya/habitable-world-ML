#!/usr/bin/env python3
"""
Habitable-world-ML: Predictor three, random forest + CNN stacking

Plausibility model (is this TOI a real planet?) built from two views of the
same candidate:
  1. Random forest on the TOI table features
  2. CNN on the folded TESS light curve (see lightcurves.py and cnn.py)
A logistic regression then combines the two probabilities (stacking).

The stacker is trained on chronological out-of-fold predictions of the
training period only, so it never sees a prediction made on data the base
model was fitted on. Candidates without a usable light curve fall back to the
random forest probability alone.

Data rules:
  * train: labeled rows created before VAL_START
  * val:   labeled rows from VAL_START up to the cutoff, used for validation
  * unresolved: PC / APC / blank rows before the cutoff, scored at the end
  * post-cutoff rows and the HWC are NOT used here

Validation (on the val period):
  confusion matrices, precision / recall / F1, PR-AUC and ROC-AUC with
  bootstrap intervals, Brier score, calibration plot, and a comparison of all
  three models on the rows that have a light curve.

Run from the project root, after lightcurves.py has downloaded some curves:
    python3 predictors/predictor_three/train_stack.py
    python3 predictors/predictor_three/train_stack.py --epochs 20 --folds 3
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_toi import (  # noqa: E402
    DEFAULT_CUTOFF,
    DEFAULT_VAL_START,
    fetch_toi,
    split_toi,
)
from get_features import FEATURES, LABEL, get_X  # noqa: E402
from lightcurves import load_views  # noqa: E402
from cnn import CNNClassifier  # noqa: E402
import evaluation as ev  # noqa: E402

OUT_DIR = ROOT / "outputs" / "predictor_three"
FIG_DIR = OUT_DIR / "figures"

RF = "Random Forest (tabular)"
CNN = "CNN (light curve)"
STACK = "Stacked"

# Columns carried into the saved prediction files (used by rank_candidates.py).
KEEP = ["toi", "toidisplay", "tid", "toi_created", "tfopwg_disp",
        "pl_orbper", "pl_rade", "pl_insol", "st_teff"]


def make_random_forest(seed=42):
    """Median imputation + random forest (200 trees, depth 10, leaves of 5+ rows)."""
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestClassifier(n_estimators=200, max_depth=10,
                               min_samples_leaf=5, random_state=seed, n_jobs=-1),
    )


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def meta_features(p_rf, p_cnn):
    """Inputs of the stacker: the two probabilities on the logit scale."""
    return np.column_stack([logit(p_rf), logit(p_cnn)])


def out_of_fold(X, G, L, has_lc, y, n_splits, epochs, seed):
    """Chronological out-of-fold probabilities of both base models.

    Each fold trains on earlier rows and predicts the next block, so the
    first block is never predicted.
    Rows must be ordered from oldest to newest.
    """
    rows, p_rf_all, p_cnn_all = [], [], []

    for fold, (fit_idx, test_idx) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(X), 1):
        print(f"\nStacking fold {fold}/{n_splits}: "
              f"{len(fit_idx)} train rows, {len(test_idx)} test rows")

        if len(np.unique(y[fit_idx])) < 2:
            print("  skipped: only one class in the training part")
            continue

        forest = make_random_forest(seed).fit(X.iloc[fit_idx], y[fit_idx])
        p_rf = forest.predict_proba(X.iloc[test_idx])[:, 1]

        p_cnn = np.full(len(test_idx), np.nan)
        fit_lc = fit_idx[has_lc[fit_idx]]
        test_lc = has_lc[test_idx]

        if len(np.unique(y[fit_lc])) == 2 and test_lc.any():
            net = CNNClassifier(epochs=epochs, seed=seed).fit(G[fit_lc], L[fit_lc], y[fit_lc])
            p_cnn[test_lc] = net.predict_proba(G[test_idx[test_lc]], L[test_idx[test_lc]])
        else:
            print("  CNN skipped for this fold (not enough light curves)")

        rows.append(test_idx)
        p_rf_all.append(p_rf)
        p_cnn_all.append(p_cnn)

    if not rows:
        sys.exit("error: no usable stacking folds.")
    return np.concatenate(rows), np.concatenate(p_rf_all), np.concatenate(p_cnn_all)


def predict_all(frame, forest, net, stacker, G, L, has_lc):
    """Probabilities of the three models for every row of frame."""
    out = frame[[c for c in KEEP if c in frame.columns]].copy()
    out["p_rf"] = forest.predict_proba(get_X(frame))[:, 1]
    out["p_cnn"] = np.nan
    out["has_lightcurve"] = has_lc

    if has_lc.any():
        out.loc[has_lc, "p_cnn"] = net.predict_proba(G[has_lc], L[has_lc])

    out["p_stack"] = out["p_rf"]            # fallback without a light curve
    if has_lc.any():
        meta = meta_features(out.loc[has_lc, "p_rf"].to_numpy(),
                             out.loc[has_lc, "p_cnn"].to_numpy())
        out.loc[has_lc, "p_stack"] = stacker.predict_proba(meta)[:, 1]
    return out


def validate(val_pred, y_val, thresholds):
    """Metrics tables and figures on the validation period."""
    rows = []
    has_lc = val_pred["has_lightcurve"].to_numpy()

    # All validation rows: RF and the stack (which falls back to RF).
    for name, column in [(RF, "p_rf"), (STACK, "p_stack")]:
        rows.append(ev.metrics_row(name, "all validation rows", y_val,
                                   val_pred[column].to_numpy(), thresholds[name]))

    # Rows with a light curve: all three models on identical rows.
    if has_lc.sum() >= 10:
        y_lc = y_val[has_lc]
        probs = {RF: val_pred.loc[has_lc, "p_rf"].to_numpy(),
                 CNN: val_pred.loc[has_lc, "p_cnn"].to_numpy(),
                 STACK: val_pred.loc[has_lc, "p_stack"].to_numpy()}
        for name, p in probs.items():
            rows.append(ev.metrics_row(name, "rows with light curve", y_lc, p, thresholds[name]))

        ev.plot_confusion_matrices(
            y_lc, probs, thresholds, FIG_DIR / "confusion_matrices.png",
            "Confusion Matrices - validation rows with a light curve")
        ev.plot_pr_roc(y_lc, probs, FIG_DIR / "precision_recall_curves.png",
                       FIG_DIR / "roc_curves.png")
        ev.plot_calibration(y_lc, probs, FIG_DIR / "probability_calibration.png")
    else:
        print("Too few validation rows with a light curve for the CNN comparison.")

    return ev.results_table(rows)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--cutoff", default=DEFAULT_CUTOFF)
    p.add_argument("--val-start", default=DEFAULT_VAL_START)
    p.add_argument("--folds", type=int, default=5,
                   help="chronological folds for the out-of-fold predictions")
    p.add_argument("--epochs", type=int, default=40, help="maximum CNN epochs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-curves", type=int, default=100,
                   help="stop if fewer training rows have a light curve")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cutoff, val_start = pd.Timestamp(args.cutoff), pd.Timestamp(args.val_start)
    if val_start >= cutoff:
        sys.exit("error: --val-start must be earlier than --cutoff")

    print("\nLoading NASA TESS data...")
    parts = split_toi(fetch_toi(), cutoff, val_start)

    # Oldest first: needed for the chronological folds and CNN early stopping.
    train = parts["train"].sort_values("toi_created", kind="stable").reset_index(drop=True)
    val = parts["val"].sort_values("toi_created", kind="stable").reset_index(drop=True)
    unresolved = parts["unresolved"].reset_index(drop=True)

    assert LABEL not in FEATURES
    assert (train["toi_created"] < cutoff).all() and (val["toi_created"] < cutoff).all()
    assert (unresolved["toi_created"] < cutoff).all()

    G_train, L_train, lc_train = load_views(train)
    G_val, L_val, lc_val = load_views(val)
    G_unres, L_unres, lc_unres = load_views(unresolved)

    print(f"Train rows: {len(train)}  with light curve: {int(lc_train.sum())}")
    print(f"Val rows:   {len(val)}  with light curve: {int(lc_val.sum())}")
    print(f"Unresolved: {len(unresolved)}  with light curve: {int(lc_unres.sum())}")

    if lc_train.sum() < args.min_curves:
        sys.exit("error: too few training rows have a light curve. "
                 "Run lightcurves.py first (see its --limit option).")

    X_train, y_train = get_X(train), train["is_planet"].to_numpy()
    y_val = val["is_planet"].to_numpy()
    if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
        sys.exit("error: train and val both need planets and non-planets.")

    # STEP 1: out-of-fold predictions from earlier-trained base models.
    oof_idx, oof_rf, oof_cnn = out_of_fold(
        X_train, G_train, L_train, lc_train, y_train,
        args.folds, args.epochs, args.seed)

    # STEP 2: stacker, fitted only where both probabilities exist.
    both = np.isfinite(oof_cnn)
    if both.sum() < 20 or len(np.unique(y_train[oof_idx][both])) < 2:
        sys.exit("error: not enough out-of-fold rows with both models to fit the stacker.")

    stacker = LogisticRegression(C=1.0, max_iter=1000)
    stacker.fit(meta_features(oof_rf[both], oof_cnn[both]), y_train[oof_idx][both])
    print(f"\nStacker weights (RF, CNN, on logit scale): "
          f"{np.round(stacker.coef_[0], 3)}, intercept {stacker.intercept_[0]:.3f}")

    # Decision thresholds come from the training out-of-fold predictions only.
    oof_stack = stacker.predict_proba(meta_features(oof_rf[both], oof_cnn[both]))[:, 1]
    y_oof = y_train[oof_idx][both]
    thresholds = {
        RF: ev.best_f1_threshold(y_train[oof_idx], oof_rf),
        CNN: ev.best_f1_threshold(y_oof, oof_cnn[both]),
        STACK: ev.best_f1_threshold(y_oof, oof_stack),
    }

    # STEP 3: final base models on ALL training rows.
    print("\nTraining final random forest...")
    forest = make_random_forest(args.seed).fit(X_train, y_train)

    print("Training final CNN...")
    net = CNNClassifier(epochs=args.epochs, seed=args.seed).fit(
        G_train[lc_train], L_train[lc_train], y_train[lc_train])

    # STEP 4: predictions for the validation period and the unresolved pool.
    val_pred = predict_all(val, forest, net, stacker, G_val, L_val, lc_val)
    val_pred["y"] = y_val
    val_pred["split"] = "val"

    unres_pred = predict_all(unresolved, forest, net, stacker, G_unres, L_unres, lc_unres)
    unres_pred["split"] = "unresolved"

    # Out-of-sample predictions of the training period (out-of-fold) + validation.
    oof_frame = train.loc[oof_idx[both], [c for c in KEEP if c in train.columns]].copy()
    oof_frame["p_rf"], oof_frame["p_cnn"] = oof_rf[both], oof_cnn[both]
    oof_frame["p_stack"] = oof_stack
    oof_frame["has_lightcurve"] = True
    oof_frame["y"] = y_oof
    oof_frame["split"] = "train_oof"
    oos_pred = pd.concat([oof_frame, val_pred], ignore_index=True)

    # STEP 5: validation.
    results = validate(val_pred, y_val, thresholds)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT_DIR / "validation_metrics.csv", index=False)
    val_pred.to_csv(OUT_DIR / "val_predictions.csv", index=False)
    unres_pred.to_csv(OUT_DIR / "unresolved_predictions.csv", index=False)
    oos_pred.to_csv(OUT_DIR / "oos_predictions.csv", index=False)

    show = ["model", "subset", "rows", "threshold", "precision", "recall", "f1",
            "pr_auc", "pr_auc_low", "pr_auc_high", "roc_auc", "brier", "TN", "FP", "FN", "TP"]
    print("\n========== VALIDATION ==========")
    print(results[show].round(3).to_string(index=False))

    print("\nSaved to outputs/predictor_three/:")
    for name in ["validation_metrics.csv", "val_predictions.csv",
                 "unresolved_predictions.csv", "oos_predictions.csv", "figures/"]:
        print(f"  {name}")
    print("\nNext: python3 predictors/predictor_three/rank_candidates.py")


if __name__ == "__main__":
    main()