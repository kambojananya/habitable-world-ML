"""Plausibility predictors: P(candidate is a real planet).

Four models, different families and/or feature sets (handout needs >= 3):

  logreg       linear      log-transformed raw columns, median-imputed, scaled
  hgb_raw      boosting    raw columns, NaN handled natively
  hgb_physics  boosting    raw + physics-derived features
  rf_physics   forest      raw + physics-derived features, median-imputed

hgb_raw vs hgb_physics isolates the effect of the features (same model);
hgb_raw vs logreg vs rf_physics compares the model families.

Every model is a sklearn Pipeline that takes the raw feature DataFrame from
features.get_X(), so imputation and scaling are fit on whatever data you call
.fit() with (train only) and nothing leaks from validation or unresolved rows.

Probabilities get multiplied into the ranking later, so each model can be
wrapped in CalibratedClassifierCV (fit on train only, via internal CV).
"""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 42

# physical constants / conversions (cgs unless noted)
G_CGS = 6.674e-8
RHO_SUN = 1.41            # mean solar density, g/cm^3
LOGG_SUN = 4.438          # solar log10(g), cgs
R_EARTH_PER_R_SUN = 0.009168
TWO_JUPITER_RADII_IN_EARTH = 22.4   # 2 * 11.2

# columns that are positive and span orders of magnitude
LOG_COLS = ["pl_orbper", "pl_trandurh", "pl_trandep", "pl_rade",
            "pl_insol", "pl_eqt", "st_rad", "st_dist"]


def _log10(s):
    """log10 that turns non-positive values into NaN instead of -inf/error."""
    return np.log10(s.where(s > 0))


def log_features(X):
    """Raw columns with the heavy-tailed ones log10-transformed."""
    out = X.copy()
    for col in LOG_COLS:
        out[col] = _log10(out[col])
    return out


def physics_features(X):
    """log_features plus quantities that expose inconsistent (false-positive-like) signals."""
    out = log_features(X)
    P, T = X["pl_orbper"], X["pl_trandurh"]

    # Stellar density implied by the transit (circular orbit, impact parameter ~0):
    #   a/R* = P / (pi * T),   rho = 3 pi (a/R*)^3 / (G P^2)
    # compared with the density implied by the catalog star (logg and radius).
    # A big mismatch is a classic sign the signal is not a planet on that star.
    a_over_rs = (P * 24.0) / (np.pi * T)
    rho_transit = 3 * np.pi * a_over_rs ** 3 / (G_CGS * (P * 86400.0) ** 2) / RHO_SUN
    rho_star = 10 ** (X["st_logg"] - LOGG_SUN) / X["st_rad"]      # solar units
    out["log_rho_ratio"] = np.log10(rho_transit.where(rho_transit > 0) / rho_star)

    # Observed depth vs the depth expected from the listed planet and star radii.
    expected_ppm = (X["pl_rade"] * R_EARTH_PER_R_SUN / X["st_rad"]) ** 2 * 1e6
    out["log_depth_ratio"] = np.log10(
        X["pl_trandep"].where(X["pl_trandep"] > 0) / expected_ppm.where(expected_ppm > 0))

    # Radii above ~2 Jupiter radii are often eclipsing binaries.
    out["giant_flag"] = (X["pl_rade"] > TWO_JUPITER_RADII_IN_EARTH).astype(float).where(
        X["pl_rade"].notna())

    return out.replace([np.inf, -np.inf], np.nan)


def _logreg():
    return Pipeline([
        ("feat", FunctionTransformer(log_features)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        # balanced weights because planets and false positives are not 50/50;
        # calibration afterwards repairs the probabilities
        ("clf", LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")),
    ])


def _hgb():
    return HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=300, max_depth=3,
        l2_regularization=1.0, random_state=SEED)


def _hgb_raw():
    return _hgb()    # raw DataFrame in, NaN handled natively


def _hgb_physics():
    return Pipeline([("feat", FunctionTransformer(physics_features)), ("clf", _hgb())])


def _rf_physics():
    return Pipeline([
        ("feat", FunctionTransformer(physics_features)),
        ("impute", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=500, min_samples_leaf=3, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED)),
    ])


DESCRIPTIONS = {
    "logreg": "Logistic regression, log-transformed raw features",
    "hgb_raw": "Gradient boosting, raw features",
    "hgb_physics": "Gradient boosting, raw + physics-derived features",
    "rf_physics": "Random forest, raw + physics-derived features",
}


def get_models(calibrate=True):
    """Return {name: unfitted estimator}. Calibration is fit inside .fit() on train only."""
    builders = {
        "logreg": _logreg,
        "hgb_raw": _hgb_raw,
        "hgb_physics": _hgb_physics,
        "rf_physics": _rf_physics,
    }
    models = {}
    for name, build in builders.items():
        est = build()
        if calibrate:
            est = CalibratedClassifierCV(est, method="sigmoid", cv=5)
        models[name] = est
    return models
