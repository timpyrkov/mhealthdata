#!/usr/bin/env python3
"""Find walking and running cadence (steps/min) from minute-level step counts.

Standalone (numpy, scipy, pandas; matplotlib only for --show).
Documentation: https://mhealthdata.readthedocs.io (page "Walking and running cadence").

Input npz: one person per file with a (days, 1440) "steps" array (dailynpz format), or a
multi-person NHANES-style file with "userid" and one row per person (minutes with
Missing/Non-wear status are excluded). Multi-person files are treated like a folder.
Step counts must be integers within 0-255 (steps per minute).

Without -n the common algorithm runs on the "steps" array (walking + running). With -n ARRAY
the NHANES-specific walking pass runs on that step-count array (walking only), e.g. steps
or scsslsteps. Activity counts / MIMS are not supported (their walking peak is not a cadence).

--impute-run fills a missing running cadence as 1.4 x walking. --impute-walk fills a missing
walking cadence with the adult (20+) average: for the given sex, corrected for height when known;
without sex the population average (sex / height from npz metadata "sex" / "height_cm",
--sex / --height, or --userdata csv). It also turns on --impute-run. Columns WalkImputed /
RunImputed say which values are imputed (1) or detected (0).

Examples:
    python find_my_cadence.py -i person.npz -s
    python find_my_cadence.py -i nhanes_wrist_steps_full.npz -n scsslsteps -o nhanes_scssl.csv
    python find_my_cadence.py -i /path/to/dailynpz -o cadence.csv --impute-run
    python find_my_cadence.py -i person.npz --impute-walk --sex female --height 165
    python find_my_cadence.py -i /path/to/dailynpz --impute-walk --userdata users.csv
"""
import argparse
import json
import os
import sys
from glob import glob
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.ndimage import convolve1d
from scipy.signal import find_peaks
from scipy.signal.windows import hann

NBINS = 256  # steps/min bins 0..255
WALK_RANGE = (80, 140)  # walking peak search window, steps/min
RUN_RATIO = (1.2, 1.8)  # running peak search window, x walking cadence
WALK_CFG = dict(window="box", width=5, model="linear", fit_range=(10, 200))
WALK_Z = 5.0  # min walking peak prominence, Poisson-noise sigmas
RUN_CFG = dict(window="box", width=3, model="none", fit_range=(0, 0))
RUN_Z = 6.0  # min running peak prominence, Poisson-noise sigmas
NHANES_WALK_CFG = dict(window="hann", width=31, model="exp", fit_range=(80, 250))
NHANES_WALK_Z = 4.0
NHANES_EXCLUDE_STATUS = (0, 3)  # NHANES status: 0 Missing, 1 Wake, 2 Sleep, 3 Non-wear, 4 Unknown
# Imputation. Running (--impute-run): RUN_IMPUTE_RATIO x walking when no running peak is found.
# Walking (--impute-walk): the average of adults (20+) with a detected peak in 4,590 Fitbit users.
# Sex and height known: sex average corrected for height; sex only: sex average; sex unknown:
# population average (sexes weighted equally). Residual SD about 7.4-8 steps/min.
RUN_IMPUTE_RATIO = 1.4
WALK_IMPUTE_MEAN = 112.5
WALK_IMPUTE_SEX = {"female": (114.7, 164.5), "male": (110.3, 178.1)}  # mean cadence, mean height (cm)
WALK_IMPUTE_HEIGHT = -0.272  # steps/min per cm of height, within sex
HEIGHT_RANGE = (120, 230)  # cm; heights outside are not used
# Bucketed data (e.g. Samsung: 10-min step totals spread evenly over the minutes) is detected
# automatically; its histogram is counted in buckets (divided by the bucket length) so that the
# Poisson-noise thresholds stay valid, and passes tuned on simulated 10-min buckets are used.
BUCKET_SIZES = (60, 30, 15, 10)  # minutes, largest first
BUCKET_MIN_FRACTION = 0.9  # fraction of active blocks that must be evenly spread
BUCKET_WALK_CFG = dict(window="hann", width=13, model="linear", fit_range=(10, 200))
BUCKET_WALK_Z = 4.0
BUCKET_RUN_CFG = dict(window="hann", width=13, model="none", fit_range=(0, 0))
BUCKET_RUN_Z = 3.0


# ---------------------------------------------------------------- histograms

def is_step_counts(x):
    """True if x is an integer array with all values within 0..255 steps/min."""
    x = np.asarray(x)
    return np.issubdtype(x.dtype, np.integer) and (x.size == 0 or (x.min() >= 0 and x.max() < NBINS))


def steps_histogram(steps, mask=None):
    """(NBINS,) number of minutes with k steps, k = 0..255 (masked-in minutes only)."""
    steps = np.asarray(steps)
    return np.bincount((steps if mask is None else steps[mask]).ravel().astype(np.int64), minlength=NBINS)


def bucket_size(steps):
    """Bucket length in minutes (1 = minute-level data) of one person's step counts: the
    largest BUCKET_SIZES whose day-aligned blocks with >= 2 steps/min on average are evenly
    spread (max - min <= 1) in at least BUCKET_MIN_FRACTION of cases."""
    x = np.asarray(steps).astype(np.int64).ravel()
    for b in BUCKET_SIZES:
        blk = x[:len(x) // b * b].reshape(-1, b)
        active = blk.sum(1) >= 2 * b
        if active.sum() >= 10 and ((blk.max(1) - blk.min(1))[active] <= 1).mean() >= BUCKET_MIN_FRACTION:
            return b
    return 1


def rowwise_histogram(x, mask=None, chunk=1000):
    """(N, NBINS) histogram of each row of a 2D step-count array (one row per person)."""
    out = np.zeros((len(x), NBINS), dtype=np.int64)
    for i in range(0, len(x), chunk):
        xc = np.asarray(x[i:i + chunk]).astype(np.int64)
        idx = xc + NBINS * np.arange(len(xc))[:, None]
        if mask is not None:
            idx = idx[mask[i:i + chunk]]
        out[i:i + chunk] = np.bincount(idx.ravel(), minlength=NBINS * len(xc)).reshape(-1, NBINS)
    return out


# ---------------------------------------------------------------- peak detection

def kernel(window, width):
    k = np.ones(width) if window == "box" else hann(width + 2)[1:-1]
    return k / k.sum()


def smooth(y, window, width):
    y = np.asarray(y, dtype=float)
    return y if width <= 1 else convolve1d(y, kernel(window, width), axis=-1, mode="nearest")


def detrend(y, model, fit_range):
    """Subtract a background trend of log(N + 1) fitted over bins fit_range; bins below
    fit_range[0] become NaN (an edge that can never hold a peak). Negative values are kept.
        linear: y = a + b x                   (least squares)
        exp:    y = A exp(b x)  log y ~ x     (least squares weighted by y)"""
    y = np.atleast_2d(np.asarray(y, dtype=float))
    if model == "none":
        return y
    x = np.arange(y.shape[-1], dtype=float)
    sl = slice(*fit_range)
    if model == "linear":
        v, w = y[:, sl], np.ones_like(y[:, sl])
    else:
        v, w = np.log(np.maximum(y[:, sl], 1e-6)), np.maximum(y[:, sl], 0.0)
    xs = x[sl]
    s, sx, sxx = w.sum(1), w @ xs, w @ xs ** 2
    sv, sxv = (w * v).sum(1), (w * v) @ xs
    det = s * sxx - sx ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(det > 0, (s * sxv - sx * sv) / det, 0.0)
        a = np.where(s > 0, (sv - b * sx) / s, 0.0)
    fit = a[:, None] + b[:, None] * x[None, :]
    out = y - (fit if model == "linear" else np.exp(np.minimum(fit, 50.0)))
    out[:, :fit_range[0]] = np.nan
    return out


def noise_sigma(hist, window, width):
    """Poisson noise std of smoothed log(N + 1): var ~ 1/(N + 1), propagated through the kernel."""
    var = 1.0 / (np.atleast_2d(np.asarray(hist, dtype=float)) + 1.0)
    return np.sqrt(var if width <= 1 else convolve1d(var, kernel(window, width) ** 2, axis=-1, mode="nearest"))


def peak_lists(hist, window, width, model, fit_range):
    """Per person: (x, z) of all true peaks, z = prominence / Poisson-noise sigma at the peak.
    True peaks have lower values on both sides (edges are never peaks); flat plateaus are
    reported at their center (scipy.signal.find_peaks)."""
    ys = detrend(smooth(np.log1p(np.atleast_2d(hist).astype(float)), window, width), model, fit_range)
    sigmas = noise_sigma(hist, window, width)
    out = []
    for y, sigma in zip(ys, sigmas):
        i0 = int(np.argmax(np.isfinite(y)))
        idx, props = find_peaks(y[i0:], prominence=0.0)
        out.append((idx + i0, props["prominences"] / sigma[idx + i0]))
    return out


def best_peak(x, z, lo, hi):
    """Most prominent peak with lo <= x <= hi as (x, z), NaN if none."""
    m = (x >= lo) & (x <= hi)
    if not m.any():
        return np.nan, np.nan
    i = np.argmax(z[m])
    return x[m][i], z[m][i]


def _two_pass(hist, walk_cfg, walk_z, run_cfg, run_z):
    walk_peaks = peak_lists(hist, **walk_cfg)
    run_peaks = None if run_cfg is None else peak_lists(hist, **run_cfg)
    out = np.full((len(hist), 2), np.nan)
    for i, (xw, zw) in enumerate(walk_peaks):
        walk, zwalk = best_peak(xw, zw, *WALK_RANGE)
        if not zwalk >= walk_z:
            continue
        out[i, 0] = walk
        if run_peaks is not None:
            run, zrun = best_peak(*run_peaks[i], RUN_RATIO[0] * walk, RUN_RATIO[1] * walk)
            if zrun >= run_z:
                out[i, 1] = run
    return out


def cadences(hist, nhanes=False, bucket=1):
    """(N, 2) float array of walking / running cadence (steps/min, NaN if not found) for an
    (N, NBINS) or (NBINS,) histogram. Two passes: walking from WALK_CFG (or NHANES_WALK_CFG),
    running from RUN_CFG searched at RUN_RATIO x walking (skipped for nhanes).
    bucket: bucket length in minutes per person (scalar or (N,)); persons with bucket > 1 use
    bucket counts (hist / bucket) and BUCKET_* passes."""
    hist = np.atleast_2d(hist)
    bucket = np.broadcast_to(np.asarray(bucket), (len(hist),))
    out = np.full((len(hist), 2), np.nan)
    for b in np.unique(bucket):
        m = bucket == b
        if b > 1:
            out[m] = _two_pass(np.rint(hist[m] / b), BUCKET_WALK_CFG, BUCKET_WALK_Z,
                               None if nhanes else BUCKET_RUN_CFG, BUCKET_RUN_Z)
        elif nhanes:
            out[m] = _two_pass(hist[m], NHANES_WALK_CFG, NHANES_WALK_Z, None, None)
        else:
            out[m] = _two_pass(hist[m], WALK_CFG, WALK_Z, RUN_CFG, RUN_Z)
    return out


# ---------------------------------------------------------------- results and imputation

def normalize_sex(sex):
    """"male" / "female" from common spellings (male, m, man, female, f, woman), else None."""
    if sex is None or (not isinstance(sex, str) and pd.isna(sex)):
        return None
    return {"m": "male", "male": "male", "man": "male", "f": "female", "female": "female", "woman": "female"}.get(
        str(sex).strip().lower())


def valid_height(height):
    """Height in cm as a float, or None if missing or outside HEIGHT_RANGE."""
    if height is None or pd.isna(height):
        return None
    height = float(height)
    return height if HEIGHT_RANGE[0] <= height <= HEIGHT_RANGE[1] else None


def walk_reference(sex=None, height=None):
    """Imputed walking cadence (steps/min): the adult average for this sex, corrected for height (cm)
    when valid; without sex the population average (height is then not used)."""
    sex = normalize_sex(sex)
    if sex is None:
        return WALK_IMPUTE_MEAN
    mean, ref = WALK_IMPUTE_SEX[sex]
    height = valid_height(height)
    return mean if height is None else mean + WALK_IMPUTE_HEIGHT * (height - ref)


def find_cadences(hist, nhanes=False, impute_run=False, bucket=1, impute_walk=False, sex=None, height=None):
    """DataFrame with integer Walking / Running (empty if not found) and, when anything is imputed,
    WalkImputed / RunImputed (1 = imputed, 0 = detected, empty = not found).
    impute_walk: a missing walking cadence is set by walk_reference (sex, height: per-person
    sequences or None); it also turns on impute_run. impute_run: a missing running cadence is set to
    RUN_IMPUTE_RATIO x walking."""
    c = cadences(hist, nhanes, bucket)
    walk, run = c[:, 0], c[:, 1]
    impute_run = impute_run or impute_walk
    walk_imp = np.zeros(len(walk), bool)
    if impute_walk:
        sex = [None] * len(walk) if sex is None else list(sex)
        height = [None] * len(walk) if height is None else list(height)
        walk_imp = ~np.isfinite(walk)
        for i in np.flatnonzero(walk_imp):
            walk[i] = np.round(walk_reference(sex[i], height[i]))
    run_imp = np.zeros(len(run), bool)
    if impute_run:
        run_imp = np.isfinite(walk) & ~np.isfinite(run)
        run = np.where(run_imp, np.round(RUN_IMPUTE_RATIO * walk), run)
    out = pd.DataFrame(dict(Walking=pd.array(walk, dtype="Int64"), Running=pd.array(run, dtype="Int64")))
    if impute_run:
        for name, value, flag in (("WalkImputed", walk, walk_imp), ("RunImputed", run, run_imp)):
            out[name] = pd.array(np.where(np.isfinite(value), flag.astype(float), np.nan), dtype="Int64")
    return out


def find_my_cadence(steps, mask=None, nhanes=False, impute_run=False, impute_walk=False, sex=None, height=None):
    """Walking / running cadence of one person from minute step counts (any shape, e.g.
    (days, 1440)). Returns a dict with Walking, Running (int or None), WalkImputed / RunImputed
    (1 / 0 / None) when imputing, and Bucket (detected bucket length in minutes, 1 = minute-level
    data). impute_walk (which turns on impute_run) uses sex ("male" / "female") and height (cm)."""
    if not is_step_counts(steps):
        raise ValueError("steps must be integer step counts within 0-255 per minute")
    b = bucket_size(steps)
    row = find_cadences(steps_histogram(steps, mask), nhanes, impute_run, b, impute_walk, [sex], [height]).iloc[0]
    return {k: None if pd.isna(v) else int(v) for k, v in row.items()} | {"Bucket": b}


# ---------------------------------------------------------------- input / output

def read_npz(path, key="steps"):
    """(uids, hist, multi, buckets, sexes, heights) with hist of shape (n_persons, NBINS), the
    detected bucket length per person, and sex / height (cm) from the npz metadata of a
    single-person file (None if not given); None if key is missing, False if the array is not
    integer step counts within 0-255."""
    with np.load(path) as d:
        if key not in d.files:
            return None
        x = d[key]
        if not is_step_counts(x):
            return False
        if "userid" in d.files:
            mask = ~np.isin(d["status"], NHANES_EXCLUDE_STATUS) if "status" in d.files else None
            buckets = np.array([bucket_size(row) for row in x])
            n = len(x)
            return d["userid"].astype(str), rowwise_histogram(x, mask), True, buckets, [None] * n, [None] * n
        uid = os.path.splitext(os.path.basename(path))[0]
        try:
            meta = json.loads(str(d["metadata"])) if "metadata" in d.files else {}
        except ValueError:
            meta = {}
        return (np.array([uid]), steps_histogram(x)[None], False, np.array([bucket_size(x)]),
                [meta.get("sex")], [meta.get("height_cm")])


def read_userdata(path):
    """{uid: (sex, height)} from a csv with a UID column and optional sex / gender (spellings as in
    normalize_sex) and height (cm) columns; the separator is detected."""
    u = pd.read_csv(path, sep=None, engine="python", dtype=str)
    cols = {c.lower().strip(): c for c in u.columns}
    uid = next((cols[c] for c in ("uid", "userid", "seqn", "id") if c in cols), None)
    if uid is None:
        sys.exit(f"Warning: no UID column in {path}. Exiting.")
    sex_col = next((cols[c] for c in ("sex", "gender") if c in cols), None)
    h_col = next((cols[c] for c in cols if c.startswith("height")), None)
    out = {}
    for _, r in u.iterrows():
        sex = normalize_sex(r[sex_col]) if sex_col else None
        height = pd.to_numeric(r[h_col], errors="coerce") if h_col else None
        out[str(r[uid]).strip()] = (sex, None if height is None or pd.isna(height) else float(height))
    return out


def bucket_note(bucket):
    return (f"Steps in {bucket}-min buckets: cadence from bucket averages, typically 4-13 steps/min "
            f"below minute-level cadence.") if bucket > 1 else ""


def is_imputed(row, column):
    """True if row[column] (WalkImputed / RunImputed) is 1."""
    value = row.get(column, 0)
    return not pd.isna(value) and value == 1


def imputation_basis(sex, height):
    """Words for what an imputed walking cadence was based on."""
    sex, valid = normalize_sex(sex), valid_height(height)
    if sex is None:
        return "population average (sex unknown)"
    if valid is not None:
        return f"{sex} average, corrected for height {valid:g} cm"
    given = height is not None and not pd.isna(height)
    return f"{sex} average (height {float(height):g} cm out of range, not used)" if given else f"{sex} average (height unknown)"


def describe(row, nhanes):
    walk = "not found" if pd.isna(row.Walking) else f"{row.Walking} steps/min"
    if is_imputed(row, "WalkImputed"):
        walk += " (imputed: no walking peak)"
    if pd.isna(row.Running):
        run = "not searched (NHANES: walking only)" if nhanes else "not found"
    else:
        run = f"{row.Running} steps/min" + (f" (imputed as {RUN_IMPUTE_RATIO} x walking)"
                                            if is_imputed(row, "RunImputed") else "")
    return walk, run


def plot(uid, hist, row, nhanes, path, bucket=1):
    """Raw log(N + 1) histogram (bin 0 left empty) with stars above the walking / running bins."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(1, NBINS)
    y = np.log1p(hist[1:].astype(float))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x, y, width=1.0, color="0.65", label="minutes per steps/min bin")
    offset = 0.04 * max(y.max(), 1.0)
    walk_imputed, run_imputed = is_imputed(row, "WalkImputed"), is_imputed(row, "RunImputed")
    for value, label, color, imputed in [(row.Walking, "walking", "C3", walk_imputed),
                                         (row.Running, "running", "C0", run_imputed)]:
        if not pd.isna(value):
            label += " (imputed)" if imputed else ""
            ax.plot(value, np.log1p(hist[value]) + offset, marker="*", ms=16, color=color, ls="none",
                    mfc="none" if imputed else color, label=f"{label}: {value} steps/min")
    walk, run = describe(row, nhanes)
    ax.set_title(f"{uid}    walking: {walk}    running: {run}", fontsize=10)
    ax.set_xlim(0, NBINS)
    ax.set_ylim(0, (y.max() + 3 * offset) if y.max() > 0 else 1)
    ax.set_xlabel("steps/min")
    ax.set_ylabel("log(N + 1), N = number of minutes")
    ax.legend(loc="upper right", fontsize=9)
    notes = []
    if pd.isna(row.Walking):
        notes.append(f"Walking cadence not found: no significant peak at {WALK_RANGE[0]}-{WALK_RANGE[1]} steps/min.")
    elif walk_imputed:
        notes.append("No walking peak: walking cadence imputed as the adult average for the given sex (and height).")
    if run_imputed:
        notes.append(f"Running peak not found: running cadence imputed as {RUN_IMPUTE_RATIO} x walking cadence.")
    elif pd.isna(row.Running) and not nhanes:
        notes.append("Running peak not found.")
    if bucket > 1:
        notes.append(bucket_note(bucket))
    if notes:
        fig.text(0.5, 0.01, "\n".join(notes), ha="center", va="bottom", fontsize=10, color="C3")
    fig.tight_layout(rect=(0, 0.05 * len(notes), 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", required=True, help="npz file or folder with npz files")
    parser.add_argument("-n", "--nhanes", default=None, metavar="ARRAY",
                        help="NHANES-specific settings (walking only) on this step-count npz array, "
                             "e.g. steps, scsslsteps (default: common settings on 'steps')")
    parser.add_argument("-s", "--show", nargs="?", const="cadence.png", default=None, metavar="PNG",
                        help="plot histogram with peaks for a single-person npz file (default: cadence.png)")
    parser.add_argument("-o", "--output", default="cadence.csv",
                        help="csv output for multiple persons (default: cadence.csv)")
    parser.add_argument("--impute-run", action="store_true",
                        help=f"impute missing running cadence as {RUN_IMPUTE_RATIO} x walking (column RunImputed)")
    parser.add_argument("--impute-walk", action="store_true",
                        help="impute missing walking cadence as the adult (20+) average: for the given sex, corrected "
                             f"for height when known; without sex {WALK_IMPUTE_MEAN} steps/min (column WalkImputed). "
                             "Also turns on --impute-run")
    parser.add_argument("--sex", choices=("male", "female"), default=None,
                        help="sex of a single person for --impute-walk (default: npz metadata, if any)")
    parser.add_argument("--height", type=float, default=None, metavar="CM",
                        help="height in cm of a single person for --impute-walk (default: npz metadata, if any)")
    parser.add_argument("--userdata", default=None, metavar="CSV",
                        help="csv with UID and optional sex / gender and height (cm) columns, for --impute-walk")
    parser.add_argument("-j", "--jobs", type=int, default=8, help="parallel readers for folders")
    args = parser.parse_args()
    if not args.output.lower().endswith(".csv"):
        parser.error(f"--output must be a .csv file: {args.output}")
    if args.show is not None and not args.show.lower().endswith(".png"):
        parser.error(f"--show must be a .png file: {args.show}")
    key = args.nhanes or "steps"
    nhanes = args.nhanes is not None

    if os.path.isdir(args.input):
        files = sorted(glob(os.path.join(args.input, "*.npz")))
        if not files:
            parser.error(f"no npz files in {args.input}")
        with Pool(args.jobs) as pool:
            parts = pool.starmap(read_npz, [(f, key) for f in files], chunksize=16)
    elif os.path.isfile(args.input):
        files, parts = [args.input], [read_npz(args.input, key)]
    else:
        parser.error(f"input not found: {args.input}")
    missing = [f for f, p in zip(files, parts) if p is None]
    if missing:
        hint = "" if args.nhanes else " (use -n ARRAY for NHANES arrays)"
        sys.exit(f"Warning: no '{key}' array in {len(missing)} npz file(s), e.g. {missing[0]}{hint}. Exiting.")
    not_steps = [f for f, p in zip(files, parts) if p is False]
    if not_steps:
        sys.exit(f"Warning: '{key}' in {not_steps[0]} is not integer step counts within 0-{NBINS - 1} per minute; "
                 f"cadence from activity counts / MIMS is not supported. Exiting.")
    uids = np.concatenate([p[0] for p in parts])
    hist = np.concatenate([p[1] for p in parts])
    buckets = np.concatenate([p[3] for p in parts])
    sexes = [s for p in parts for s in p[4]]
    heights = [h for p in parts for h in p[5]]
    multi = len(parts) > 1 or parts[0][2]
    if args.userdata:
        known = read_userdata(args.userdata)
        for i, uid in enumerate(uids):
            sex, height = known.get(str(uid), (None, None))
            sexes[i] = sex or sexes[i]
            heights[i] = height if height is not None else heights[i]
    if not multi:
        sexes[0] = args.sex or sexes[0]
        heights[0] = args.height if args.height is not None else heights[0]
    elif args.sex or args.height is not None:
        print("Note: --sex / --height are only used for a single person; use --userdata for several.")
    res = find_cadences(hist, nhanes, args.impute_run, buckets, args.impute_walk, sexes, heights)
    res.insert(0, "UID", uids)

    if not multi:
        row = res.iloc[0]
        walk, run = describe(row, nhanes)
        print(f"UID: {row.UID}\nWalking: {walk}\nRunning: {run}")
        if is_imputed(row, "WalkImputed"):
            print(f"Note: walking cadence imputed from the {imputation_basis(sexes[0], heights[0])}.")
        if buckets[0] > 1:
            print(f"Note: {bucket_note(buckets[0])}")
        if args.show is not None:
            plot(row.UID, hist[0], row, nhanes, args.show, buckets[0])
            print(f"Plot saved to {args.show}")
        return

    if args.show is not None:
        print("Note: --show is only used for a single-person npz file; ignored.")
    if (buckets > 1).any():
        res["Bucket"] = buckets
    res.to_csv(args.output, index=False)
    imputing = args.impute_run or args.impute_walk
    walk_det = (res.WalkImputed == 0).fillna(False).mean() if imputing else res.Walking.notna().mean()
    run_det = (res.RunImputed == 0).fillna(False).mean() if imputing else res.Running.notna().mean()
    print(f"{len(res)} persons: walking detected {walk_det:.1%}"
          + (f", imputed {(res.WalkImputed == 1).sum()}" if args.impute_walk else "")
          + f"; running detected {run_det:.1%}"
          + (f", imputed {(res.RunImputed == 1).sum()}" if imputing else "") + f". Saved to {args.output}"
          + (f"\nNote: {(buckets > 1).sum()} persons with bucketed steps (column Bucket, minutes); their cadence "
             f"comes from bucket averages, typically 4-13 steps/min below minute-level." if (buckets > 1).any() else ""))


if __name__ == "__main__":
    main()
