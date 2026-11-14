"""Feature selection for the plausibility models.

Only measured values are used. Two kinds of columns are deliberately left out:
  * tfopwg_disp (the label) and anything derived from it
  * the *err1/err2/lim/symerr columns, because whether a row has refined
    uncertainties can depend on how far along its vetting got, which could
    leak the outcome indirectly
Identifiers and sky position (tid, toi, ra, dec) are also left out, they say
nothing about whether a signal is a planet.
"""
import pandas as pd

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
