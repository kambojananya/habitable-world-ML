"""
    Habitable-world-ml: Habitable-zone scoring for predictors

    There are two project-defined heuristics, both defined from measured values only 

    1. Habitable-zone category and score
       The stellar-flux limits of the habitable zone depend on the star's
       temperature (Kopparapu et al. 2013, ApJ 765, 131; erratum 2014,
       ApJL 787, L29; 1 Earth-mass coefficients).
           conservative zone: between the maximum-greenhouse and the
                              runaway-greenhouse limits
           optimistic zone:   between the early-Mars and the recent-Venus
                              limits
       Score = category weight (conservative 1.0, optimistic 0.5, outside 0.0)
               x radius similarity to Earth.
 
  2. Earth similarity
       exp(-|ln radius| - |ln insolation|), highest for an Earth-sized planet
       receiving Earth's flux.
 
These numbers are NOT probabilities of habitability. Being in the habitable
zone does not prove a planet is habitable, and the weights are project
assumptions.
 
Input columns (TOI names): st_teff (K), pl_insol (Earth = 1), pl_rade (Earth radii).
"""

import numpy as np 
import pandas as pd

# Flux limit S_eff = S_sun + a*T + b*T^2 + c*T^3 + d*T^4, with T = Teff - 5780 K.
# Order: S_sun, a, b, c, d
COEFFICIENTS = {
    "recent_venus":       (1.776, 2.136e-4, 2.533e-8, -1.332e-11, -3.097e-15),
    "runaway_greenhouse": (1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15),
    "maximum_greenhouse": (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16),
    "early_mars":         (0.320, 5.547e-5, 1.526e-9, -2.874e-12, -5.011e-16),
}

# The polynomial is only defined thor this range os stellar temperatures (K)
TEFF_RANGE = (2600.0, 7200.0)

# Project defined weights of the habitable-zone categories
CATEGORY_WEIGHT = {"conservative": 1.0, "optimistic": 0.5, "outside": 0}

def flux_limit(teff, boundary):
    """
    Stellar flux (Earth=1) at one habitable-zone boundary
    """

    s_sun, a, b, c, d = COEFFICIENTS[boundary]

    t = teff - 5780.0
    return s_sun + t *(a + t * (b + t *(c + t*d)))

def _numeric(series):
    """
    Numbers only: text becomes NaN, infinities becomes NaN.
    """
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def radius_similarity(radius):
    """
    1 for an Earth-sized planet, smaller the further the radius is from 1.
    """
    return np.exp(-np.abs(np.log(radius)))


def earth_similarity(df):
    """
    Earth-similarity from radius and insolation (NaN when either is unusable)
    """
    radius = _numeric(df["pl_rade"])
    insolation = _numeric(df["pl_insol"])

    usable = (radius > 0) & (insolation > 0)

    score = np.exp(-np.abs(np.log(radius.where(usable)))
                 - np.abs(np.log(insolation.where(usable))))

    return score.to_numpy(dtype=float)


def classify_habitable_zone(df):
    """
    Add `hz_category` and `hz_score` to a copy of df

    hz_category: conservation / optismistic / outside / unknown
    hz_score: Category weight x radius similarity, NaN for unknown rows 
    
    """

    result = df.copy()

    teff = _numeric(result["st_teff"])
    insolation = _numeric(result["pl_insol"])
    radius = _numeric(result["pl_rade"])

    usable = (
        teff.between(*TEFF_RANGE)
        & (insolation > 0)
        & (radius > 0)
    )

    # Higher flux means a hotter orbit, so each zone runs from its low-flux
    in_conservative = usable & insolation.between(
        flux_limit(teff, "maximum_greenhouse"), flux_limit(teff, "runaway_greenhouse"))

    in_optimistic = usable & insolation.between(
        flux_limit(teff, "early_mars"), flux_limit(teff, "recent_venus"))

    category = pd.Series("unknown", index=result.index)
    category[usable] = "outside"
    category[in_optimistic] = "optimistic"
    category[in_conservative] = "conservative"
    result["hz_category"] = category

    weight = category.map(CATEGORY_WEIGHT)

    result["hz_score"] = weight * radius_similarity(radius.where(usable))

    return result