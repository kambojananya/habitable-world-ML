"""Value of confirming a candidate: is it in the habitable zone, and is it small enough to be rocky?

Value V is between 0 and 1 and deliberately has few moving parts, so a
non-expert can follow a ranking:

    V = (habitable-zone credit) x (rocky-size flag)

Habitable zone (from the planet's insolation `pl_insol` and the star's
temperature `st_teff`):
    conservative HZ  -> 1.0    runaway-greenhouse inner edge to maximum-greenhouse outer edge
    optimistic HZ    -> 0.5    recent-Venus inner edge to early-Mars outer edge
    outside / unknown-> 0.0
Size:
    radius <= 1.6 Earth radii -> 1 (likely rocky), otherwise 0

SOURCED numbers
  * HZ flux boundaries: Kopparapu et al. (2013), ApJ 765, 131, Table 3. The
    coefficients below were typed from memory: CHECK THEM AGAINST TABLE 3
    BEFORE YOU CITE THEM. (Sanity check: for the Sun they give 0.75, 0.97, 1.70
    and 1.77 AU for recent Venus, runaway greenhouse, maximum greenhouse and
    early Mars, matching the paper's solar values.)
  * Valid Teff range for those fits: 2600 K - 7200 K (same paper). Outside it
    the HZ status is "unknown" and V = 0.
  * Rocky radius cutoff 1.6 R_earth: Rogers (2015), ApJ 801, 41 (also
    consistent with the Fulton et al. 2017 radius gap). CHECK THE EXACT VALUE
    IN THE PAPER YOU CITE.

DESIGN CHOICE (not from the literature): the 0.5 credit for the optimistic
zone. combine.py can vary it as a sensitivity analysis, and the report should
say it is a judgment call.

Usage (from the repo root):  python3 src/value.py   (prints a summary of the unresolved pool)
"""
import argparse

import numpy as np
import pandas as pd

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

# Kopparapu et al. (2013) Table 3: S_eff = S0 + a*T + b*T^2 + c*T^3 + d*T^4, T = Teff - 5780 K
KOPPARAPU = {
    "recent_venus":       (1.7753, 1.4316e-4, 2.9875e-9, -7.5702e-12, -1.1635e-15),
    "runaway_greenhouse": (1.0512, 1.3242e-4, 1.5418e-8, -7.9895e-12, -1.8328e-15),
    "maximum_greenhouse": (0.3438, 5.8942e-5, 1.6558e-9, -3.0045e-12, -5.2983e-16),
    "early_mars":         (0.3179, 5.4513e-5, 1.5313e-9, -2.7786e-12, -4.8997e-16),
}
TEFF_MIN, TEFF_MAX = 2600.0, 7200.0   # validity range of the fits

ROCKY_MAX_RADIUS = 1.6                # Earth radii, Rogers (2015)
OPTIMISTIC_CREDIT = 0.5               # design choice, see module docstring


def seff(teff, name):
    """Stellar flux (Earth = 1) at a habitable-zone boundary for a star of temperature teff."""
    s0, a, b, c, d = KOPPARAPU[name]
    t = teff - 5780.0
    return s0 + a * t + b * t ** 2 + c * t ** 3 + d * t ** 4


def hz_class(insol, teff):
    """'conservative', 'optimistic', 'outside' or 'unknown' for each planet."""
    valid = insol.notna() & teff.between(TEFF_MIN, TEFF_MAX)
    # a planet is inside a zone when its insolation is between the outer and inner flux limits
    cons = valid & (insol <= seff(teff, "runaway_greenhouse")) & (insol >= seff(teff, "maximum_greenhouse"))
    opt = valid & (insol <= seff(teff, "recent_venus")) & (insol >= seff(teff, "early_mars"))
    return pd.Series(np.select([~valid, cons, opt], ["unknown", "conservative", "optimistic"],
                               default="outside"), index=insol.index)


def value_table(df, optimistic_credit=OPTIMISTIC_CREDIT):
    """Return hz_class, rocky flag and V for every row of df."""
    cls = hz_class(df["pl_insol"], df["st_teff"])
    credit = cls.map({"conservative": 1.0, "optimistic": optimistic_credit}).fillna(0.0)
    rocky = (df["pl_rade"] <= ROCKY_MAX_RADIUS).fillna(False)   # unknown radius -> not rocky
    out = pd.DataFrame({"hz_class": cls, "rocky": rocky, "V": credit * rocky.astype(float)},
                       index=df.index)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    pool = split_toi(fetch_toi(refresh=args.refresh), CUTOFF, VAL_START)["unresolved"]
    vt = value_table(pool)
    print(f"unresolved pool: {len(pool)} candidates\n")
    print(pd.crosstab(vt["hz_class"], vt["rocky"], margins=True).to_string())
    print(f"\ncandidates with V > 0: {(vt['V'] > 0).sum()}  "
          f"(conservative HZ and rocky: {((vt['V'] == 1.0)).sum()})")

if __name__ == "__main__":
    main()
