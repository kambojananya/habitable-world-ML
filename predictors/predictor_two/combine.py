"""Combine plausibility P and value V into a ranked shortlist under a telescope-night budget.

Two ways of combining (the handout needs at least two):

  expected_value   score = P x V
                   One number: the chance it is real, times how much we want it if it is.
  gate_then_rank   drop candidates whose P is below a gate, rank the rest by V
                   (ties broken by P). The gate is NOT a literature number: it is the
                   probability threshold that maximises F1 on the validation slice,
                   so it comes from your own data.

For each budget (in nights) the shortlist is the exact best set under the knapsack
in budget.py, maximising the total score. The script then compares the strategies
on top-k overlap, on the expected number of real conservative-HZ rocky planets in
the shortlist, and on how stable the ranking is when the training set is resampled.

Usage (from the repo root):
  python3 src/combine.py [--model hgb_raw] [--budgets 10 20 40] [--top 20]
                         [--n-boot 20] [--strategy expected_value] [--gate 0.7] [--refit-all] [--refresh]

Validation labels are only used to pick the model's gate. The post-cutoff rows are never touched.
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

import budget
import predictors
import value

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

CUTOFF = pd.Timestamp(DEFAULT_CUTOFF)
VAL_START = pd.Timestamp(DEFAULT_VAL_START)


REPORT_DIR = Path(__file__).resolve().parents[2] / "reports"
TIE_BREAK = 0.01   # weight of P when gate_then_rank breaks ties on V


def score_expected_value(P, V, gate):
    return P * V


def score_gate_then_rank(P, V, gate):
    return np.where(P >= gate, V * (1.0 + TIE_BREAK * P), 0.0)


STRATEGIES = {"expected_value": score_expected_value, "gate_then_rank": score_gate_then_rank}


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.nanargmax(f1[:-1])])


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def top_k(score, k):
    """Positions of the k best candidates with a positive score."""
    order = np.argsort(-score, kind="stable")[:k]
    return [int(i) for i in order if score[i] > 0]


def fit_predict(model_name, train_df, pool_df):
    model = predictors.get_models()[model_name]
    model.fit(features.get_X(train_df), train_df["is_planet"])
    return model.predict_proba(features.get_X(pool_df))[:, 1]


def bootstrap_stability(train_df, pool_df, V, gate, model_name, k, n_boot, seed=0):
    """Refit on resampled training rows, rescore the pool, see how much the top-k moves."""
    rng = np.random.default_rng(seed)
    base_P = fit_predict(model_name, train_df, pool_df)
    base = {name: top_k(fn(base_P, V, gate), k) for name, fn in STRATEGIES.items()}
    jac = {name: [] for name in STRATEGIES}
    hits = {name: np.zeros(len(pool_df)) for name in STRATEGIES}
    for _ in range(n_boot):
        resampled = train_df.iloc[rng.integers(0, len(train_df), len(train_df))]
        P_b = fit_predict(model_name, resampled, pool_df)
        for name, fn in STRATEGIES.items():
            tk = top_k(fn(P_b, V, gate), k)
            jac[name].append(jaccard(base[name], tk))
            hits[name][tk] += 1
    return base, {n: float(np.mean(j)) for n, j in jac.items()}, {n: h / n_boot for n, h in hits.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--model", default="hgb_raw", choices=list(predictors.DESCRIPTIONS))
    parser.add_argument("--budgets", type=float, nargs="+", default=[10, 20, 40])
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--n-boot", type=int, default=20)
    parser.add_argument("--strategy", default="expected_value", choices=list(STRATEGIES))
    parser.add_argument("--gate", type=float, default=None,
                        help="override the gate (default: best-F1 threshold on validation)")
    parser.add_argument("--refit-all", action="store_true",
                        help="refit on train + validation before scoring the pool")
    args = parser.parse_args()

    df = data.fetch_toi(refresh=args.refresh)
    parts = data.split_toi(df)
    train, val, pool = parts["train"], parts["val"], parts["unresolved"].reset_index(drop=True)
    assert train["toi_created"].max() < data.CUTOFF and val["toi_created"].max() < data.CUTOFF
    assert pool["toi_created"].max() < data.CUTOFF
    assert features.LABEL not in features.FEATURES

    # --- gate: chosen from validation predictions of a model fit on train only ---
    val_model = predictors.get_models()[args.model]
    val_model.fit(features.get_X(train), train["is_planet"])
    gate = best_f1_threshold(val["is_planet"].to_numpy(), val_model.predict_proba(features.get_X(val))[:, 1])
    if args.gate is not None:
        gate = args.gate
    print(f"model {args.model}   gate = {gate:.3f}"
          + ("" if args.gate is not None else " (best-F1 threshold on validation)"))

    # --- plausibility for the unresolved pool ---
    fit_df = pd.concat([train, val]) if args.refit_all else train
    P = fit_predict(args.model, fit_df, pool)
    print(f"pool of {len(pool)} candidates scored by a model fit on {len(fit_df)} labeled rows\n")

    # --- value and cost ---
    vt = value.value_table(pool)
    costs = budget.estimate_costs(pool)
    table = pool[["toidisplay", "tfopwg_disp", "pl_rade", "pl_insol", "st_teff", "st_tmag"]].copy()
    table["P"] = P
    table = table.join(vt).join(costs)
    V = table["V"].to_numpy()
    cost = table["cost_nights"].to_numpy()
    cons_rocky = ((table["hz_class"] == "conservative") & table["rocky"]).to_numpy()
    print(f"V > 0 for {int((V > 0).sum())} candidates; conservative-HZ rocky: {int(cons_rocky.sum())}; "
          f"cost imputed for {int(table['cost_imputed'].sum())}")

    # --- strategies compared without a budget ---
    scores = {name: fn(P, V, gate) for name, fn in STRATEGIES.items()}
    k = args.top
    tops = {name: top_k(s, k) for name, s in scores.items()}
    names = list(STRATEGIES)
    print(f"\nTop-{k} overlap between strategies (no budget): "
          f"{jaccard(tops[names[0]], tops[names[1]]):.2f} Jaccard")

    # --- budgeted shortlists ---
    os.makedirs(REPORT_DIR, exist_ok=True)
    chosen = {}
    print(f"\n{'budget':>7} {'strategy':<16}{'picked':>7}{'nights':>8}{'exp. real HZ rocky':>20}")
    for B in args.budgets:
        for name in names:
            sel = budget.knapsack(scores[name], cost, B)
            chosen[(name, B)] = sel
            exp_real = P[sel][cons_rocky[sel]].sum()
            print(f"{B:>7g} {name:<16}{len(sel):>7}{cost[sel].sum():>8.1f}{exp_real:>20.2f}")
            out = table.iloc[sel].assign(score=scores[name][sel]).sort_values("score", ascending=False)
            out.to_csv(os.path.join(REPORT_DIR, f"shortlist_{name}_{B:g}nights.csv"), index=False)
    print()
    for name in names:
        for b1, b2 in zip(args.budgets, args.budgets[1:]):
            print(f"{name}: list at {b1:g} nights vs {b2:g} nights overlap "
                  f"{jaccard(chosen[(name, b1)], chosen[(name, b2)]):.2f}")
    for B in args.budgets:
        print(f"budget {B:g}: strategies agree on {jaccard(chosen[(names[0], B)], chosen[(names[1], B)]):.2f}")

    # --- the shortlist a non-expert would read ---
    B_mid = args.budgets[len(args.budgets) // 2]
    sel = chosen[(args.strategy, B_mid)]
    show = table.iloc[sel].assign(score=scores[args.strategy][sel]).sort_values("score", ascending=False)
    show = show.head(args.top)[["toidisplay", "tfopwg_disp", "P", "hz_class", "pl_rade",
                                "pl_insol", "st_teff", "st_tmag", "cost_nights", "score"]]
    show.insert(0, "rank", range(1, len(show) + 1))
    print(f"\nShortlist: strategy {args.strategy}, budget {B_mid:g} nights "
          f"(P = chance it is a real planet, hz_class = habitable-zone status)")
    print(show.round(3).to_string(index=False))

    # --- stability under resampling ---
    if args.n_boot > 0:
        print(f"\nStability: refitting on {args.n_boot} resampled training sets, top-{k} (no budget)")
        base, mean_jac, hit_rate = bootstrap_stability(fit_df, pool, V, gate, args.model, k, args.n_boot)
        for name in names:
            stable = int((hit_rate[name][base[name]] >= 0.8).sum())
            print(f"  {name:<16} mean Jaccard vs full-data list {mean_jac[name]:.2f}; "
                  f"{stable}/{len(base[name])} of its picks appear in >=80% of resamples")


if __name__ == "__main__":
    main()
