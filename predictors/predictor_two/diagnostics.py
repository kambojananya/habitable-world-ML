"""Diagnostics: is the ~0.92 PR-AUC real, and will it transfer to the unresolved pool?

Five checks, all fit on the training slice only (post-cutoff rows are never touched):

  1. Permutation importance of the best raw-feature model. One or two features
     dominating is the signal to go and find out why.
  2. Missingness by class. If planets and false positives are missing different
     columns, the model may be reading "how far did vetting get?" instead of
     "does this look like a planet?".
  3. A model that sees ONLY the missing/not-missing pattern. If it beats the
     base rate by a lot, missingness alone leaks the label.
  4. Adversarial validation: can a classifier tell labeled rows from the
     unresolved pool? If yes, the pool differs from what the models trained on
     (covariate shift) and validation scores will not transfer cleanly.
  5. Paired bootstrap of PR-AUC differences between models, a fairer test than
     comparing two overlapping intervals.

Usage (from the repo root):  python3 src/diagnostics.py [--refresh]
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import sys
from pathlib import Path
# Import existing project files. (Files inside the scripts folder)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from prepare_toi import (
    DEFAULT_CUTOFF,
    DEFAULT_VAL_START,
    fetch_toi,
    split_toi,
)

from get_features import FEATURES, LABEL, get_X

import predictors

CUTOFF = pd.Timestamp(DEFAULT_CUTOFF)
VAL_START = pd.Timestamp(DEFAULT_VAL_START)



def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def paired_bootstrap(y, p_a, p_b, n=1000, seed=0):
    """Mean and 95% interval of PR-AUC(a) - PR-AUC(b) on resampled validation rows."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() in (0, len(idx)):
            continue
        diffs.append(average_precision_score(y[idx], p_a[idx])
                     - average_precision_score(y[idx], p_b[idx]))
    diffs = np.array(diffs)
    return diffs.mean(), np.percentile(diffs, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="re-download the TOI table")
    args = parser.parse_args()

    df = fetch_toi(refresh=args.refresh)
    parts = split_toi(df, CUTOFF, VAL_START)
    train, val, pool = parts["train"], parts["val"], parts["unresolved"]
    assert train["toi_created"].max() < CUTOFF and val["toi_created"].max() < CUTOFF
    assert LABEL not in FEATURES

    X_train, X_val, X_pool = (get_X(d) for d in (train, val, pool))
    y_train, y_val = train["is_planet"].to_numpy(), val["is_planet"].to_numpy()
    print(f"train {len(train)}  val {len(val)}  unresolved pool {len(pool)}")

    # ---- 1. permutation importance -------------------------------------------------
    section("1. Permutation importance (hgb_raw, validation PR-AUC drop when a column is shuffled)")
    raw_model = predictors.get_models(calibrate=False)["hgb_raw"].fit(X_train, y_train)
    imp = permutation_importance(raw_model, X_val, y_val, scoring="average_precision",
                                 n_repeats=20, random_state=0)
    order = np.argsort(-imp.importances_mean)
    for i in order:
        print(f"  {X_val.columns[i]:<14} {imp.importances_mean[i]:+.4f}  (+/- {imp.importances_std[i]:.4f})")
    print("  Read: one feature far above the rest deserves a look at why it is so informative.")

    # ---- 2. missingness by class ---------------------------------------------------
    section("2. Share of rows with the value MISSING, by class")
    labeled = pd.concat([train, val])
    X_lab = get_X(labeled)
    planets = X_lab[labeled["is_planet"] == 1].isna().mean()
    fps = X_lab[labeled["is_planet"] == 0].isna().mean()
    unres = X_pool.isna().mean()
    table = pd.DataFrame({"planets": planets, "false_pos": fps, "unresolved": unres})
    table["gap"] = (table["planets"] - table["false_pos"]).abs()
    print(table.round(3).to_string())
    print("  Read: a large planets-vs-false_pos gap means missingness itself carries the label.")

    # ---- 3. missingness-only model -------------------------------------------------
    section("3. Model that sees ONLY which values are missing")
    miss_model = HistGradientBoostingClassifier(max_depth=3, random_state=0)
    miss_model.fit(X_train.isna().astype(int), y_train)
    p_miss = miss_model.predict_proba(X_val.isna().astype(int))[:, 1]
    print(f"  PR-AUC {average_precision_score(y_val, p_miss):.3f}   "
          f"ROC-AUC {roc_auc_score(y_val, p_miss):.3f}   "
          f"(no information would give PR-AUC {y_val.mean():.3f}, ROC-AUC 0.500)")
    print("  Read: well above those floors means the missing pattern leaks the label.")

    # ---- 4. adversarial validation -------------------------------------------------
    section("4. Can a classifier tell labeled rows from the unresolved pool?")
    X_all = pd.concat([X_lab, X_pool])
    y_all = np.r_[np.zeros(len(X_lab)), np.ones(len(X_pool))]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    p_adv = cross_val_predict(HistGradientBoostingClassifier(max_depth=3, random_state=0),
                              X_all, y_all, cv=cv, method="predict_proba")[:, 1]
    print(f"  ROC-AUC {roc_auc_score(y_all, p_adv):.3f}   (0.5 = indistinguishable, near 1.0 = very different)")
    med = pd.DataFrame({"labeled_median": X_lab.median(), "unresolved_median": X_pool.median()})
    print(med.round(2).to_string())
    print("  Read: a high AUC means the pool differs from the training data. Say so in the")
    print("  known-weaknesses section and treat the validation scores as optimistic.")

    # ---- 5. paired bootstrap between models ----------------------------------------
    section("5. Paired bootstrap of PR-AUC differences on the validation slice")
    probas = {}
    for name, model in predictors.get_models(calibrate=True).items():
        model.fit(X_train, y_train)
        probas[name] = model.predict_proba(X_val)[:, 1]
    ref = "hgb_raw"
    for name, p in probas.items():
        if name == ref:
            continue
        mean, (lo, hi) = paired_bootstrap(y_val, probas[ref], p)
        verdict = "no clear difference" if lo <= 0 <= hi else (
            f"{ref} better" if lo > 0 else f"{name} better")
        print(f"  PR-AUC({ref}) - PR-AUC({name:<12}) = {mean:+.3f}  95% [{lo:+.3f}, {hi:+.3f}]  -> {verdict}")


if __name__ == "__main__":
    main()
