#!/usr/bin/env python3
"""
Habitable-world-ML: TESS light curves for the CNN

A light curve is the brightness of a star measured over time. The TOI table
only holds a few summary numbers per candidate (period, depth, ...), the light
curve is the raw signal those numbers were fitted from. The CNN looks at the
SHAPE of the dip, which the summary numbers cannot show.

For each candidate this module:
  1. downloads the SPOC 2-minute light curves of its star from MAST
     (all sectors, using the lightkurve package),
  2. removes slow trends with a running median that skips the transits,
  3. folds the curve on the TOI period and transit time,
  4. bins it into two fixed-length "views":
       global view  GLOBAL_BINS bins over the whole orbit
       local view   LOCAL_BINS bins, +/- LOCAL_HALF_WIDTH transit durations
                    around the transit (the local view follows the paper's idea
                    of zooming on the transit shape)
     Fluxes are expressed in units of the TOI transit depth, so a transit of
     the expected depth reaches about -1.
  5. caches both views in data/lightcurves/ (one small .npz per TOI), so the
     download only happens once. Re-running continues where it stopped.

Needs (on your machine): pip install lightkurve
Needs internet access to MAST. Downloading a few thousand stars takes hours,
start small with --limit.

Run from the project root:
    python3 predictors/predictor_three/lightcurves.py --limit 50
    python3 predictors/predictor_three/lightcurves.py            # everything missing
    python3 predictors/predictor_three/lightcurves.py --summary  # only show cache status
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_toi import (  # noqa: E402
    DEFAULT_CUTOFF,
    DEFAULT_VAL_START,
    fetch_toi,
    split_toi,
)

LC_DIR = ROOT / "data" / "lightcurves"

GLOBAL_BINS = 201
LOCAL_BINS = 61
LOCAL_HALF_WIDTH = 1.5      # in transit durations
BTJD_OFFSET = 2457000.0     # TESS time = BJD - 2457000
MIN_IN_TRANSIT_POINTS = 5

# Statuses that are final (saved to the cache). Download errors are not saved,
# so a network problem is retried on the next run.
FINAL_STATUSES = {"ok", "no_data", "bad_parameters",
                  "too_few_transit_points", "sparse_views"}


# --------------------------------------------------------------------------
# Light-curve processing (numpy only, no download needed)
# --------------------------------------------------------------------------

def ephemeris(row):
    """Period, transit time (BTJD), duration (days), depth (ppm) of one TOI."""
    try:
        period = float(row["pl_orbper"])
        t0 = float(row["pl_tranmid"])
        duration = float(row["pl_trandurh"]) / 24.0
        depth = float(row["pl_trandep"])
    except (KeyError, TypeError, ValueError):
        return None

    values = np.array([period, t0, duration, depth])
    if not np.all(np.isfinite(values)) or min(period, duration, depth) <= 0:
        return None

    if t0 > 2.4e6:          # given as BJD, convert to BTJD
        t0 -= BTJD_OFFSET
    return period, t0, duration, depth


def detrend(time, flux, period, t0, duration):
    """Divide out slow trends using a running median that ignores the transits.

    The curve is split at data gaps, the in-transit points are replaced by an
    interpolation before filtering, so the transit itself is not removed.
    """
    order = np.argsort(time)
    time, flux = time[order], flux[order]

    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    in_transit = np.abs(phase) < 0.75 * duration

    trend = np.full(len(time), np.nan)
    breaks = np.where(np.diff(time) > 0.5)[0] + 1

    start = 0
    for stop in list(breaks) + [len(time)]:
        t_seg, f_seg = time[start:stop], flux[start:stop]
        keep = ~in_transit[start:stop]

        if keep.sum() >= 10:
            filled = np.interp(t_seg, t_seg[keep], f_seg[keep])
            cadence = np.median(np.diff(t_seg)) if len(t_seg) > 1 else 0.0
            if cadence > 0:
                size = int(max(3 * duration, 0.5) / cadence)
                size = min(max(size, 3), len(filled))
                if size % 2 == 0:
                    size -= 1
                trend[start:stop] = median_filter(filled, size=size, mode="nearest")
        start = stop

    good = np.isfinite(trend) & (trend > 0)
    return time[good], flux[good] / trend[good]


def bin_view(x, y, low, high, n_bins):
    """Median of y in n_bins equal bins of x over [low, high).

    Empty bins are filled by interpolation. Returns (view, share_of_bins_filled)
    or (None, 0.0) when there is too little data.
    """
    keep = (x >= low) & (x < high)
    x, y = x[keep], y[keep]
    if x.size < 2:
        return None, 0.0

    index = np.minimum(((x - low) / (high - low) * n_bins).astype(int), n_bins - 1)
    medians = pd.Series(y).groupby(index).median()

    view = np.full(n_bins, np.nan)
    view[medians.index.to_numpy()] = medians.to_numpy()
    filled = np.isfinite(view)
    if filled.sum() < 2:
        return None, 0.0

    view = np.interp(np.arange(n_bins), np.flatnonzero(filled), view[filled])
    return view.astype(np.float32), float(filled.mean())


def make_views(time, flux, ephem):
    """Turn a raw light curve into (global_view, local_view).

    Returns ((global_view, local_view), "ok") or (None, reason).
    """
    period, t0, duration, depth_ppm = ephem

    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    finite = np.isfinite(time) & np.isfinite(flux)
    if finite.sum() < 100:
        return None, "no_data"

    t, f = detrend(time[finite], flux[finite], period, t0, duration)
    if len(t) < 100:
        return None, "no_data"

    # Remove upward outliers (flares, cosmic rays), keep the dips.
    residual = f - 1.0
    sigma = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    if sigma > 0:
        keep = residual < 5 * sigma
        t, f = t[keep], f[keep]

    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period    # days
    if np.sum(np.abs(phase) < 0.5 * duration) < MIN_IN_TRANSIT_POINTS:
        return None, "too_few_transit_points"

    # Depth units: the expected transit bottom is about -1.
    scaled = np.clip((f - 1.0) / (depth_ppm * 1e-6), -5.0, 5.0)

    global_view, _ = bin_view(phase / period, scaled, -0.5, 0.5, GLOBAL_BINS)
    local_view, local_filled = bin_view(
        phase / duration, scaled,
        -LOCAL_HALF_WIDTH, LOCAL_HALF_WIDTH, LOCAL_BINS,
    )
    if global_view is None or local_view is None or local_filled < 0.5:
        return None, "sparse_views"

    return (global_view, local_view), "ok"


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------

def view_path(toi, tid):
    return LC_DIR / f"TIC{int(tid)}_TOI{float(toi):.2f}.npz"


def save_views(toi, tid, status, views=None):
    LC_DIR.mkdir(parents=True, exist_ok=True)
    if views is None:
        global_view = local_view = np.zeros(0, dtype=np.float32)
    else:
        global_view, local_view = views
    np.savez(view_path(toi, tid), status=np.array(status),
             global_view=global_view, local_view=local_view)


def cached_status(toi, tid):
    """Status saved for a TOI, or None when it is not cached yet."""
    path = view_path(toi, tid)
    if not path.exists():
        return None
    with np.load(path) as z:
        return str(z["status"])


def load_views(df):
    """Load the cached views for the rows of df.

    Returns (global_views, local_views, has_lightcurve). Rows without a usable
    light curve are zeros and has_lightcurve is False for them.
    """
    n = len(df)
    global_views = np.zeros((n, GLOBAL_BINS), dtype=np.float32)
    local_views = np.zeros((n, LOCAL_BINS), dtype=np.float32)
    has_lc = np.zeros(n, dtype=bool)

    for i, (toi, tid) in enumerate(zip(df["toi"], df["tid"])):
        if pd.isna(toi) or pd.isna(tid):
            continue
        path = view_path(toi, tid)
        if not path.exists():
            continue
        with np.load(path) as z:
            if str(z["status"]) == "ok":
                global_views[i] = z["global_view"]
                local_views[i] = z["local_view"]
                has_lc[i] = True

    return global_views, local_views, has_lc


# --------------------------------------------------------------------------
# Download (needs lightkurve and internet access)
# --------------------------------------------------------------------------

def download_flux(tic, download_dir, keep_fits=False):
    """All SPOC 2-minute sectors of one star as (time, flux), or None."""
    import lightkurve as lk     # imported here so the rest works without it

    results = lk.search_lightcurve(
        f"TIC {int(tic)}", mission="TESS", author="SPOC", exptime=120
    )
    if len(results) == 0:
        return None

    try:
        collection = results.download_all(download_dir=str(download_dir))
        if collection is None:
            return None

        times, fluxes = [], []
        for lc in collection:
            lc = lc.remove_nans()
            flux = np.asarray(lc.flux.value, dtype=float)
            if len(flux) == 0:
                continue
            times.append(np.asarray(lc.time.value, dtype=float))
            fluxes.append(flux / np.nanmedian(flux))     # per-sector normalisation

        if not times:
            return None
        return np.concatenate(times), np.concatenate(fluxes)
    finally:
        if not keep_fits:
            shutil.rmtree(Path(download_dir) / "mastDownload", ignore_errors=True)


def process_star(tic, rows, download_dir, keep_fits=False):
    """Download one star and build the views of every TOI that belongs to it.

    Returns {toi: (status, views)}. Download errors raise, so the caller can
    skip saving them.
    """
    ephems = {toi: ephemeris(row) for toi, row in rows.items()}
    valid = {toi: e for toi, e in ephems.items() if e is not None}

    outcome = {toi: ("bad_parameters", None)
               for toi, e in ephems.items() if e is None}
    if not valid:
        return outcome

    data = download_flux(tic, download_dir, keep_fits=keep_fits)
    if data is None:
        outcome.update({toi: ("no_data", None) for toi in valid})
        return outcome

    time, flux = data
    for toi, ephem in valid.items():
        views, status = make_views(time, flux, ephem)
        outcome[toi] = (status, views)
    return outcome


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--splits", nargs="+", default=["train", "val", "unresolved"],
                   choices=["train", "val", "unresolved", "post_cutoff"],
                   help="which parts of the TOI table to download "
                        "(post_cutoff is left out by default, it is the final holdout)")
    p.add_argument("--limit", type=int, default=None,
                   help="download at most this many stars in this run")
    p.add_argument("--retry-failed", action="store_true",
                   help="try again for TOIs saved as no_data or similar")
    p.add_argument("--keep-fits", action="store_true",
                   help="keep the downloaded FITS files (large)")
    p.add_argument("--download-dir", default=str(LC_DIR / "_mast"),
                   help="temporary folder for the FITS files")
    p.add_argument("--summary", action="store_true",
                   help="only show what is already cached")
    p.add_argument("--cutoff", default=DEFAULT_CUTOFF)
    p.add_argument("--val-start", default=DEFAULT_VAL_START)
    return p.parse_args(argv)


def print_summary(table):
    status = [cached_status(toi, tid) if pd.notna(toi) and pd.notna(tid) else "bad_parameters"
              for toi, tid in zip(table["toi"], table["tid"])]
    counts = pd.Series(status).fillna("not downloaded").value_counts()
    print("\nCache status of the selected TOIs:")
    print(counts.to_string())


def main(argv=None):
    args = parse_args(argv)
    cutoff, val_start = pd.Timestamp(args.cutoff), pd.Timestamp(args.val_start)
    if val_start >= cutoff:
        sys.exit("error: --val-start must be earlier than --cutoff")

    parts = split_toi(fetch_toi(), cutoff, val_start)
    table = pd.concat([parts[name] for name in args.splits])
    table = table.dropna(subset=["toi", "tid"]).drop_duplicates("toi")
    print(f"\nSelected TOIs: {len(table)}  ({', '.join(args.splits)})")

    if args.summary:
        print_summary(table)
        return

    # Which TOIs still need work?
    pending = []
    for _, row in table.iterrows():
        status = cached_status(row["toi"], row["tid"])
        if status is None or (args.retry_failed and status != "ok"):
            pending.append(row)
    pending = pd.DataFrame(pending)
    print(f"Still to process: {len(pending)}")

    if pending.empty:
        print_summary(table)
        return

    try:
        import lightkurve  # noqa: F401
    except ImportError:
        sys.exit("error: lightkurve is not installed. Run: pip install lightkurve")

    stars = list(pending.groupby("tid"))
    if args.limit is not None:
        stars = stars[:args.limit]

    for number, (tic, group) in enumerate(stars, start=1):
        rows = {row["toi"]: row for _, row in group.iterrows()}
        try:
            outcome = process_star(tic, rows, args.download_dir, args.keep_fits)
        except Exception as err:    # network or archive problem: retry next run
            print(f"[{number}/{len(stars)}] TIC {int(tic)}: error, will retry "
                  f"({type(err).__name__}: {err})")
            continue

        for toi, (status, views) in outcome.items():
            if status in FINAL_STATUSES:
                save_views(toi, tic, status, views)
        summary = ", ".join(sorted({s for s, _ in outcome.values()}))
        print(f"[{number}/{len(stars)}] TIC {int(tic)} ({len(rows)} TOI): {summary}")

    print_summary(table)


if __name__ == "__main__":
    main()