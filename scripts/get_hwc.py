#!/usr/bin/env python3
"""
    Download and load the Habitable World Catalog (HWC) from PHL @ UPR Arecibo


    The HWC lists confirmed exoplanets with habitability flags. 

    The purpose of it inside the project? 
    It is used as VALIDATION ONLY...not training as it is not long-enough.
    Habitability flags are derived from radius / flux / temperature rules, so training a model would only re-learn these rules.

    Download page:  https://phl.upr.edu/hwc/data

    Usage:
    ./get_hwc.py      #Use the cached data/hwc.csv
    ./get_hwc.py --refresh --url URL      #Download again

"""


# Necessary imports for the program
import argparse
import os
import shutil
import sys
import zipfile 
from datetime import date
from urllib.request import urlretrieve


import numpy as np 
import pandas as pd 

# Page where the URL download link is located
HWC_PAGE = "https://phl.upr.edu/hwc/data"

HWC_URL = "https://www.hpcf.upr.edu/~abel/phl/hwc/data/hwc.csv.zip" 

# It is the default folder where the data is going to be stored
DEFAULT_DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "data")


# HWC columns are renamed so that the follow the structure from TESS DATA and it's validation
RENAME = {
    "P_NAME": "name",
    "P_RADIUS": "pl_rade",
    "P_FLUX": "pl_insol",
    "S_TEMPERATURE": "st_teff",
    "P_PERIOD": "pl_orbper",
    "P_DETECTION": "detection", 
}

REQUIRED = list(RENAME) + [
    "P_HABITABLE", "P_HABZONE_CON", "P_HABZONE_OPT", "P_ESI"
]

def _check_catalog(path, url):
    """
    Raise ValueError is file inside path is not structured as HWC csv
    """
    try:
        header = pd.read_csv(path, nrows=0).columns
    except Exception:
        header = []

    if any(column not in header for column in REQUIRED):
        raise ValueError(
            f"The file downloaded from {url} is not the HWC catalog csv "
            f"(a web page or the wrong file?) Use the correct link on {HWC_PAGE} to download the catalog"
        )


def fetch_hwc(data_dir=DEFAULT_DATA_DIR, refresh=False, url=HWC_URL):
    """
    Download the HWC (or reuse the cached one) and return the raw Dataframe
    """
    os.makedirs(data_dir, exist_ok=True)
    raw_path = os.path.join(data_dir, "hwc.csv")

    if refresh or not os.path.exists(raw_path):
        if not url: 
            raise RuntimeError(
                f"No HWC file at {raw_path} and no download link set.\n"
            )

        print(f"Downloading HWC into {raw_path} ...")
        tmp_download = os.path.join(data_dir, "hwc_download.tmp")
        tmp_csv = raw_path + ".tmp"

        try: 
            urlretrieve(url, tmp_download)

            if zipfile.is_zipfile(tmp_download):
                # The zipfile holds the catalog, and we only take the biggest csv
                
                with zipfile.ZipFile(tmp_download) as zf:
                    csv_names = [n for n in zf.namelist()
                                if n.lower().endswith(".csv")]

                    if not csv_names:
                        raise ValueError("No .csv file inside the HWC.zip")

                    biggest = max(csv_names, key=lambda n: 
                                zf.getinfo(n).file_size)
                    
                    with zf.open(biggest) as src, open(tmp_csv, "wb") as dst:
                        shutil.copyfileobj(src, dst)

                candidate = tmp_csv
            else:
                candidate = tmp_download

            # Only replace the cached catalog with a file that is HWC (Anything else is rejected)
            _check_catalog(candidate, url)
            os.replace(candidate, raw_path)
        finally:
            for leftover in (tmp_download, tmp_csv):
                if os.path.exists(leftover):
                    os.remove(leftover)

        with open(os.path.join(data_dir, "hwc_fecthed_on.txt"), "w") as f:
            f.write(date.today().isoformat() + "\n")
    else:
        print(f"Using cached HWC table: {raw_path}")

    return pd.read_csv(raw_path, low_memory=False)


def standardize_hwc(raw):
    """
    Keep the columns needed, renamed them to match the TOI-side scoring
    """

    missing = [c for c in REQUIRED if c not in raw.columns]

    if missing:
        raise ValueError(f"HWC file is missing columns: {missing}")

    df = raw[REQUIRED].rename(columns=RENAME).copy()

    # P_HABITABLE: 0 = not habitable, 1 = conservative, 2 = optimistic
    df["hwc_habitable"] = df["P_HABITABLE"].fillna(0).astype(int)
    df["hwc_con"] = df["P_HABZONE_CON"].fillna(0).astype(int)
    df["hwc_opt"] = df["P_HABZONE_OPT"].fillna(0).astype(int)
    df["hwc_esi"] = pd.to_numeric(df["P_ESI"], errors="coerce")

    return df.drop(columns=["P_HABITABLE", "P_HABZONE_CON", "P_HABZONE_OPT", "P_ESI"])


def load_hwc(data_dir=DEFAULT_DATA_DIR, refresh=False, url=HWC_URL):
    """
    Fetch (or reuse) the catalog and return it in the standard layout
    """
    return standardize_hwc(fetch_hwc(data_dir, refresh=refresh, url=url))

def match_to_toi(hwc, toi, tolerance=0.02):
    """
    Match HWC planets named TOI-xxx to rows of a TOI-style table. 

    A planet matches when the TOI number agrees and the orbital period is withing `tolerance`.
    Planet letters (b,c,d) are not used becase they do now follow .01 .02 numbering reliably
    
    `toi` needs the columns `toi` and `pl_orbper`

    Returns a DataFrame with the index labels `hwc_index` and `toi_index`
    
    """

    t = toi.dropna(subset=["toi", "pl_orbper"])

    groups = {int(k): g for k, g in t.groupby(np.floor(t["toi"]).astype(int))}

    numbers = hwc["name"].astype(str).str.extract(r"^TOI-(\d+)")[0]

    pairs = []

    for idx, number in numbers.items():
        if pd.isna(number):
            continue
        candidates = groups.get(int(number))
        period = hwc.at[idx, "pl_orbper"]

        if candidates is None or pd.isna(period) or period <= 0:
            continue

        diff = (candidates["pl_orbper"] - period).abs() / period

        best = diff.idxmin()

        if diff[best] <= tolerance:
            pairs.append((idx, best))

    return pd.DataFrame(pairs, columns=["hwc_index", "toi_index"])

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument("--refresh", action="store_true", 
                   help="download the catalog again even if a cached copy exists")

    p.add_argument("--url", default=HWC_URL, help="direct link to the HWC csv or zip")

    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR, 
                   help="where the catalog is cached")

    return p.parse_args(argv)

def main(argv=None):
    args = parse_args(argv)

    try:
        hwc = load_hwc(args.data_dir, refresh=args.refresh, url=args.url)
    except (RuntimeError, ValueError, OSError) as err:
        sys.exit(f"error:{err}")

    print(f"\nCatalog planets: {len(hwc)}")
    print(f"Potentially habitable (conservative + optimistic): "
          f"{int((hwc['hwc_habitable'] > 0).sum())}")
    print(f"Named TOI-xxx: {int(hwc['name'].astype(str).str.startswith('TOI-').sum())}")

if __name__ == "__main__":
    main()
    
