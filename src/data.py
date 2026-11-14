"""Loading and splitting the TESS Objects of Interest (TOI) table.

The table comes from the NASA Exoplanet Archive. It is live, so a snapshot is
cached in data/ and the fetch date is recorded next to it.
"""
import os
from datetime import date
from urllib.request import urlretrieve

import pandas as pd

TOI_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    "?query=select+*+from+toi&format=csv"
)
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RAW_PATH = os.path.join(DATA_DIR, "toi_raw.csv")

# Handout rule: train/validate only on rows created before this date.
# Anything newer is saved for the final "unseen candidates" check.
CUTOFF = pd.Timestamp("2026-09-01")

# Time-based validation: the newest labeled rows are held out, so we test on
# candidates created after the ones the model was trained on.
VAL_START = pd.Timestamp("2023-01-01")

# tfopwg_disp -> label. CP/KP are confirmed/known planets, FP/FA are rejected.
PLANET = {"CP", "KP"}
NOT_PLANET = {"FP", "FA"}
# PC, APC and blank are still undecided; this is the pool we rank at the end.
UNRESOLVED = {"PC", "APC", ""}


def fetch_toi(refresh=False):
    """Download the TOI table (or reuse the cached copy) and return a DataFrame."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if refresh or not os.path.exists(RAW_PATH):
        urlretrieve(TOI_URL, RAW_PATH)
        with open(os.path.join(DATA_DIR, "fetched_on.txt"), "w") as f:
            f.write(date.today().isoformat() + "\n")
    df = pd.read_csv(RAW_PATH)
    df["toi_created"] = pd.to_datetime(df["toi_created"])
    # a blank disposition is read as NaN, make it an empty string again
    df["tfopwg_disp"] = df["tfopwg_disp"].fillna("")
    return df


def split_toi(df):
    """Split the table into the pieces used by the project.

    Returns a dict with:
      train       labeled rows created before VAL_START
      val         labeled rows created from VAL_START up to CUTOFF
      unresolved  PC / APC / blank rows created before CUTOFF (the pool to rank)
      post_cutoff every row created on/after CUTOFF (not touched until the end)
    """
    post_cutoff = df[df["toi_created"] >= CUTOFF]
    known = df[df["toi_created"] < CUTOFF].copy()

    labeled = known[known["tfopwg_disp"].isin(PLANET | NOT_PLANET)].copy()
    labeled["is_planet"] = labeled["tfopwg_disp"].isin(PLANET).astype(int)

    unresolved = known[known["tfopwg_disp"].isin(UNRESOLVED)].copy()

    return {
        "train": labeled[labeled["toi_created"] < VAL_START],
        "val": labeled[labeled["toi_created"] >= VAL_START],
        "unresolved": unresolved,
        "post_cutoff": post_cutoff,
    }
