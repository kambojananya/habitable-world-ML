#!/usr/bin/env python3
""" Download and split the TESS Objectss of Interest (TOI) table.

The table comes from the NASA Exoplanet Archive. It is currently live.
The main apporach to get the data is to capture a snapshot of the data and 
the date next to it. 

Usage of this python script 
    
    ./prepare_toi.py   ----> It will use cached snapshot and then write splits
    
    ./prepare_toi.py --refresh ---> Re-download the table
    
    ./prepare_toi.py --cutoff 2026-09-01 --val-start 2023-01-01 ---> 
    Define cutoffs and the starts of validation for the TOI splits
    
    ./prepare_toi.py --no-save   -------> Small summary
"""

# To read arguments from command line
import argparse

# To handle operating system dependent functionality
import os 

# To interact with the interpreter
import sys

# Import the date class to handle the date variables
from datetime import date

# Import the function that let us create a request for content from a website
# urlencod is used to build the query in terms that are more readable for humans
from urllib.request import urlretrieve
from urllib.parse import urlencode

# Pandas for data analysis and manipulation 
import pandas as pd 

# From Nasa Exoplanet Archive, build the query following the instructions from TAP under 
# "Retrieving Table Schema" option
BASE = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
query = "select * from toi"

TOI_URL = f"{BASE}?{urlencode({'query': query, 'format': 'csv'})}"

# Create a default directory where data is going to be stored
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

# Rule: Train/Validation only on rows before this date. (September 1, 2026)
# Any other rows are saved for the final "unseen candidates" check
# At the end, the model should be evaluated with these unseen candidates
DEFAULT_CUTOFF = "2026-09-01"

# Validation is time-based: The newest labeled rows are held out, so we test on candidates created after 
# the ones the model was trained on. Spliting data into two sets: Before 2023 is for training, and afterwards 
# is for validation
DEFAULT_VAL_START = "2023-01-01"

# Based on tfopwg_disp labels: 

# Planet detected (tfopwg_disp = CP or KP)
PLANET = {"CP", "KP"}

# Not a Planet detected (tfopwg_disp = FP or FA)
NOT_PLANET = {"FP","FA"}

# Unresolved candidates (tfopwg_disp = PC or APC or blank)
# Something to notice, this table accepts null or empty entries, and those are our main focus on that label.
UNRESOLVED = {"PC", "APC", ""}


def fetch_toi(data_dir=DEFAULT_DATA_DIR, refresh=False):
    """
    Download the TOI table (or reuse cached copy) and return a DataFrame (Use Pandas)
    """

    # Construct the directory where the data is going to be stored
    os.makedirs(data_dir, exist_ok=True)

    # Append the file with the table
    raw_path = os.path.join(data_dir, "toi_raw.csv")

    # Check if there is a cached version
    if refresh or not os.path.exists(raw_path):
        print(f"Downloading TOI table to {raw_path}")
        temp_path = raw_path + ".tmp"
        urlretrieve(TOI_URL, temp_path)
        # Replace the cached after downloading
        os.replace(temp_path, raw_path)

        with open(os.path.join(data_dir, "fetched_on.txt"), "w") as f:
            f.write(date.today().isoformat() + "\n")
    else: 
        # No download needed
        print(f"Using cached TOI table: {raw_path}")

    # Read the CSV with the data
    df = pd.read_csv(raw_path)

    # Save the date time when the TOI was created
    df["toi_created"] = pd.to_datetime(df["toi_created"])

    # Fill the NaN values as "", so that they are empty strings
    df["tfopwg_disp"] = df["tfopwg_disp"].fillna("")

    return df

def split_toi(df, cutoff, val_start):
    """
    Split the table into training, and validation sets

    Returns a dictionary with:
     - train_set ---> Rows created before val_start
     - val_set ----> Rows created after val_start
     - unresolved ---> PC / APC / blank rows created before cutoff (not touched until end)
    """

    post_cutoff = df[df["toi_created"] >= cutoff]

    known = df[df["toi_created"] < cutoff].copy()

    labeled = known[known["tfopwg_disp"].isin(PLANET | NOT_PLANET)].copy()

    labeled["is_planet"] = labeled["tfopwg_disp"].isin(PLANET).astype(int)

    unresolved = known[known["tfopwg_disp"].isin(UNRESOLVED)].copy()

    return {
        "train_set": labeled[labeled["toi_created"] < val_start],
        "val_set": labeled[labeled["toi_created"] >= val_start],
        "unresolved": unresolved,
        "post_cutoff": post_cutoff
    }

def parse_args(argv=None):
    """
    Documentation for the script
    
    """
    
    p = argparse.ArgumentParser(description=__doc__, 
                                formatter_class=argparse.RawDescriptionHelpFormatter)

    p.add_argument("--refresh", action="store_true",
                   help="re-download the table even if a cached copy existed")

    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR, 
                   help="where the raw snapshot is cached (default: ../data)")

    p.add_argument("--out-dir", default=None, 
                   help="where to write the split CSVs (default: <data-dir>/splits)")

    p.add_argument("--cutoff", default=DEFAULT_CUTOFF, 
                    help=f"""train/validate on rows that are before this date 
                    (default: {DEFAULT_CUTOFF})""")

    p.add_argument("--val-start", default=DEFAULT_VAL_START, 
                   help=f"""Labeled rows after this date are part of 
                   the validation set (default: {DEFAULT_VAL_START})""")

    p.add_argument("--no-save", action="store_true",
                   help="Print summary only, do not write split CSVs")

    return p.parse_args(argv)


def main(argv=None):
    args=parse_args(argv)
    cutoff = pd.Timestamp(args.cutoff)
    val_start = pd.Timestamp(args.val_start)

    if val_start >= cutoff:
        sys.exit("error: --val-start must be earlier than --cutoff")

    df = fetch_toi(args.data_dir, refresh=args.refresh)
    splits = split_toi(df, cutoff, val_start)

    print(f"""\nTotal rows: {len(df)} (cutoff {cutoff.date()}, 
                validation from {val_start.date()})""")

    for name, part in splits.items():
        print(f"{name:<12}{len(part):>7}")

    if not args.no_save:
        out_dir = args.out_dir or os.path.join(args.data_dir, "splits")
        os.makedirs(out_dir, exist_ok=True)
        for name, part in splits.items():
            part.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
        print(f"\nSaved splits to {os.path.abspath(out_dir)}")
 
 
if __name__ == "__main__":
    main()
    

