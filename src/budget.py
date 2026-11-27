"""Telescope-night cost model and the budgeted selection (a small knapsack).

A candidate's cost is the radial-velocity time needed to confirm it:

  1. planet mass from radius   Chen & Kipping (2017), ApJ 834, 17 ("Forecaster")
  2. stellar mass from logg and radius:  M = g R^2 / G
  3. RV semi-amplitude          K = 0.0895 m/s * (Mp/Mearth) * (P/1 yr)^(-1/3) * (M*/Msun)^(-2/3)
  4. nights  ~  (K_REF / K)^2  *  10^(0.4 (Tmag - TMAG_REF))
     The detection time grows as the signal gets smaller (squared) and the
     star gets fainter (photon-limited exposures).

The shape of the cost (steps 1-4) comes from standard relations. The ABSOLUTE
scale, NIGHTS_AT_REF, is a PLACEHOLDER. The handout requires any number not
derived from your data to cite a source, so set it from the real observing
requirements in "Quantifying the Observational Effort Required for the Radial
Velocity Characterization of TESS Planets" and write the citation in the report.
Until then, budgets are in "reference-target nights" and should be reported that way.

Constants typed from memory (CHECK against the papers before citing):
  Chen & Kipping terran branch R = 1.008 M^0.279, neptunian branch R = 0.808 M^0.589,
  transition at 2.04 Mearth, Jovian transition at 131.6 Mearth.
"""
import numpy as np
import pandas as pd

# Chen & Kipping (2017): R = C * M^S
TERRAN_C, TERRAN_S = 1.008, 0.279
NEPTUNIAN_C, NEPTUNIAN_S = 0.808, 0.589
TERRAN_MAX_MASS = 2.04       # Earth masses
JOVIAN_MIN_MASS = 131.6      # Earth masses (mass is capped here: radius stops constraining it)
TERRAN_MAX_RADIUS = TERRAN_C * TERRAN_MAX_MASS ** TERRAN_S

LOGG_SUN = 4.438             # solar log10(g), cgs
RV_K_EARTH = 0.0895          # m/s, Earth around the Sun (circular orbit, sin i = 1)

TMAG_REF = 10.0              # reference star brightness
K_REF = 1.0                  # m/s, reference signal size
NIGHTS_AT_REF = 1.0          # PLACEHOLDER: cite the RV-effort paper and replace
MIN_NIGHTS = 0.1             # floor so no target is free (also the knapsack grid step)
STAR_MASS_RANGE = (0.08, 3.0)  # clip implausible logg/radius combinations (hydrogen-burning limit up)


def planet_mass(radius):
    """Planet mass (Earth masses) from radius (Earth radii), Chen & Kipping (2017)."""
    terran = (radius / TERRAN_C) ** (1.0 / TERRAN_S)
    neptunian = (radius / NEPTUNIAN_C) ** (1.0 / NEPTUNIAN_S)
    mass = np.where(radius < TERRAN_MAX_RADIUS, terran, neptunian)
    return pd.Series(np.minimum(mass, JOVIAN_MIN_MASS), index=radius.index).where(radius.notna())


def stellar_mass(logg, radius):
    """Stellar mass in solar units from surface gravity and radius."""
    m = 10 ** (logg - LOGG_SUN) * radius ** 2
    return m.clip(*STAR_MASS_RANGE)


def rv_semi_amplitude(mass_earth, period_days, mstar_sun):
    """RV semi-amplitude in m/s for a circular, edge-on orbit (transiting planets are close to edge-on)."""
    return RV_K_EARTH * mass_earth * (period_days / 365.25) ** (-1.0 / 3.0) * mstar_sun ** (-2.0 / 3.0)


def estimate_costs(df):
    """Return a DataFrame with cost_nights and cost_imputed for each row of df.

    Rows whose cost cannot be computed (a missing radius, period, star size or
    brightness) get the pool median cost and cost_imputed = True, so they are
    not silently dropped but can be flagged in the report.
    """
    mp = planet_mass(df["pl_rade"])
    ms = stellar_mass(df["st_logg"], df["st_rad"])
    k = rv_semi_amplitude(mp, df["pl_orbper"], ms)
    nights = NIGHTS_AT_REF * 10 ** (0.4 * (df["st_tmag"] - TMAG_REF)) * (K_REF / k) ** 2
    nights = nights.replace([np.inf, -np.inf], np.nan)
    imputed = nights.isna()
    nights = nights.fillna(nights.median()).clip(lower=MIN_NIGHTS)
    return pd.DataFrame({"cost_nights": nights, "cost_imputed": imputed})


def knapsack(scores, costs, budget, step=MIN_NIGHTS):
    """Pick the set of candidates with the highest total score within `budget` nights.

    Exact 0/1 knapsack by dynamic programming. Costs are rounded UP to a grid of
    `step` nights, so the chosen set never exceeds the budget. Candidates with a
    score of zero are never chosen. Returns the positions (into scores) selected.
    """
    scores = np.asarray(scores, dtype=float)
    w = np.ceil(np.asarray(costs, dtype=float) / step - 1e-9).astype(int)
    cap = int(np.floor(budget / step + 1e-9))
    n = len(scores)
    best = np.zeros(cap + 1)
    take = np.zeros((n, cap + 1), dtype=bool)
    for i in range(n):
        wi = w[i]
        if scores[i] <= 0 or wi > cap:
            continue
        cand = best[: cap + 1 - wi] + scores[i]        # uses the values from before item i
        better = cand > best[wi:]
        take[i, wi:] = better
        best[wi:] = np.where(better, cand, best[wi:])
    chosen, c = [], cap
    for i in range(n - 1, -1, -1):
        if take[i, c]:
            chosen.append(i)
            c -= w[i]
    return np.array(sorted(chosen), dtype=int)
