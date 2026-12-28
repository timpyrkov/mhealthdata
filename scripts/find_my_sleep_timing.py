#!/usr/bin/env python3
"""Find average go-to-sleep time, wake-up time and sleep duration from a minute-level sleep track.

Reads one npz with a (days, 1440) "sleep" array (any non-zero stage, awake included, counts as
sleep). Sleep periods are continuous runs of sleep, with gaps of up to SLEEP_GAP_TOL minutes
bridged; only periods lasting SLEEP_DUR_MIN..SLEEP_DUR_MAX minutes are kept.

Times of day are averaged on the 24-hour circle: the dominant peak of a periodically smoothed
histogram of the times (as in https://github.com/timpyrkov/circleclust) gives a reference, every
time is moved by +-1440 min to within 12 h of it, and the shifted times are averaged as usual.
So 23:50, 00:10 and 00:20 average to 00:07, not to 08:07.

Example:
    python find_my_sleep_timing.py -i Wearable.npz
"""
import argparse
import json
import sys

import numpy as np

from mhealthdata.utils import find_intervals

MIN_PER_DAY = 1440
SLEEP_GAP_TOL = 120  # gaps of up to this many minutes inside a sleep period are bridged
SLEEP_DUR_MIN = 240  # shortest sleep period kept, minutes
SLEEP_DUR_MAX = 720  # longest sleep period kept, minutes
CIRC_WINDOW = 180  # smoothing window of the circular histogram, minutes
CIRC_BINS_PER_WINDOW = 9  # histogram bins per smoothing window (CircleClust default)


# ---------------------------------------------------------------- sleep periods

def sleep_binary(sleep):
    """Flattened 0/1 track: 1 for any non-zero sleep stage (awake included)."""
    return (np.asarray(sleep).ravel() > 0).astype(np.int8)


def sleep_intervals(sleep, tol=SLEEP_GAP_TOL, dmin=SLEEP_DUR_MIN, dmax=SLEEP_DUR_MAX):
    """(K, 2) [start, end) minute indexes of sleep periods on the flattened track: continuous
    sleep with gaps of up to ``tol`` minutes bridged, lasting dmin..dmax minutes."""
    idx = find_intervals(sleep_binary(sleep), tol=tol)
    dur = idx[:, 1] - idx[:, 0] if len(idx) else np.zeros(0, int)
    return idx[(dur >= dmin) & (dur <= dmax)]


# ---------------------------------------------------------------- times of day on a circle
# _hann_window and _periodic_smooth are taken from circleclust (MIT, T. Pyrkov).

def _hann_window(n):
    """Normalized Hann window of length n."""
    w = np.hanning(n)
    return w / w.sum() if w.sum() != 0 else w


def _periodic_smooth(x, bins_per_window):
    """Smooth a periodic 1D sequence with a Hann window (wrap-around padding)."""
    win = max(3, int(bins_per_window))
    win += 1 - win % 2
    pad = win // 2
    return np.convolve(np.pad(np.asarray(x, float), (pad, pad), mode="wrap"), _hann_window(win), mode="valid")


def circular_reference(t, period=MIN_PER_DAY, window=CIRC_WINDOW):
    """Center of the dominant peak (period units) of the periodically smoothed histogram of t.
    A flat-topped maximum gives the center of its plateau."""
    nbins = CIRC_BINS_PER_WINDOW * max(1, int(round(period / window)))
    h, _ = np.histogram(np.mod(t, period), bins=np.linspace(0.0, period, nbins + 1))
    s = _periodic_smooth(h, CIRC_BINS_PER_WINDOW)
    top = np.flatnonzero(np.isclose(s, s.max()))
    # plateau center on the circle: the longest run of maxima, unwrapped around its first bin
    runs = np.split(top, np.flatnonzero(np.diff(top) > 1) + 1)
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == nbins - 1:
        runs = [np.concatenate([runs[-1] - nbins, runs[0]])] + runs[1:-1]
    run = max(runs, key=len)
    return float(np.mod((run.mean() + 0.5) * period / nbins, period))


def unwrap_times(t, ref, period=MIN_PER_DAY):
    """Move each time by a multiple of the period to within [ref - period/2, ref + period/2)."""
    t = np.mod(np.asarray(t, float), period)
    return ref + np.mod(t - ref + period / 2, period) - period / 2


def circular_mean_std(t, period=MIN_PER_DAY):
    """Mean (in [0, period)) and standard deviation of times of day, midnight rollover handled."""
    t = np.asarray(t, float)
    if t.size == 0:
        return np.nan, np.nan
    u = unwrap_times(t, circular_reference(t, period), period)
    return float(np.mod(u.mean(), period)), float(u.std(ddof=1)) if u.size > 1 else 0.0


# ---------------------------------------------------------------- result

def find_my_sleep_timing(sleep, tol=SLEEP_GAP_TOL, dmin=SLEEP_DUR_MIN, dmax=SLEEP_DUR_MAX):
    """Average sleep timing of one person from a (days, 1440) sleep array (or its flattened track).

    Returns a dict: ``Nights`` (sleep periods kept), ``Sleep`` / ``Wake`` (mean go-to-sleep and
    wake-up time, minutes past midnight in [0, 1440)), ``SleepStd`` / ``WakeStd`` (minutes),
    ``Duration`` / ``DurationStd`` (minutes). Times are NaN when no period is kept."""
    idx = sleep_intervals(sleep, tol, dmin, dmax)
    onset, wake = idx[:, 0] % MIN_PER_DAY, idx[:, 1] % MIN_PER_DAY
    dur = (idx[:, 1] - idx[:, 0]).astype(float)
    s, s_sd = circular_mean_std(onset)
    w, w_sd = circular_mean_std(wake)
    return {"Nights": int(len(idx)), "Sleep": s, "SleepStd": s_sd, "Wake": w, "WakeStd": w_sd,
            "Duration": float(dur.mean()) if dur.size else np.nan,
            "DurationStd": float(dur.std(ddof=1)) if dur.size > 1 else (0.0 if dur.size else np.nan)}


def hhmm(minutes):
    """Minutes past midnight -> 'HH:MM' (rounded to the minute)."""
    m = int(round(minutes)) % MIN_PER_DAY
    return f"{m // 60:02d}:{m % 60:02d}"


def hmin(minutes):
    """Duration in minutes -> 'H h MM min'."""
    m = int(round(minutes))
    return f"{m // 60} h {m % 60:02d} min"


# ---------------------------------------------------------------- input / output

def read_sleep(path):
    """(sleep, clock) from an npz file; exits with a message when the file is not usable."""
    try:
        d = np.load(path)
    except (OSError, ValueError) as e:
        sys.exit(f"Warning: cannot read {path}: {e}. Exiting.")
    with d:
        if "sleep" not in d.files:
            sys.exit(f"Warning: no 'sleep' array in {path}. Exiting.")
        sleep = d["sleep"]
        if sleep.ndim != 2 or sleep.shape[1] != MIN_PER_DAY:
            sys.exit(f"Warning: 'sleep' in {path} has shape {sleep.shape}, expected (days, {MIN_PER_DAY}). Exiting.")
        if "idate" in d.files and len(d["idate"]) != len(sleep):
            sys.exit(f"Warning: 'idate' has {len(d['idate'])} days but 'sleep' has {len(sleep)} in {path}. Exiting.")
        if not np.issubdtype(sleep.dtype, np.number) or np.any(~np.isfinite(sleep)) or np.any(sleep < 0):
            sys.exit(f"Warning: 'sleep' in {path} must hold non-negative numbers. Exiting.")
        if not np.any(sleep > 0):
            sys.exit(f"Warning: 'sleep' in {path} has no non-zero values. Exiting.")
        clock = None
        if "metadata" in d.files:
            try:
                clock = json.loads(str(d["metadata"])).get("sleep_clock")
            except (ValueError, AttributeError):
                clock = None
    return sleep, clock


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input", required=True, help="npz file with a (days, 1440) 'sleep' array")
    a = p.parse_args(argv)
    sleep, clock = read_sleep(a.input)
    r = find_my_sleep_timing(sleep)
    print(f"Sleep periods: {r['Nights']} ({SLEEP_DUR_MIN // 60}-{SLEEP_DUR_MAX // 60} h, "
          f"gaps up to {SLEEP_GAP_TOL} min bridged; {len(sleep)} days in file)")
    if r["Nights"] == 0:
        print("No sleep period of the required length found.")
        return r
    print(f"Go-to-sleep: {hhmm(r['Sleep'])} (SD {r['SleepStd']:.0f} min)")
    print(f"Wake-up:     {hhmm(r['Wake'])} (SD {r['WakeStd']:.0f} min)")
    print(f"Duration:    {hmin(r['Duration'])} (SD {r['DurationStd']:.0f} min)")
    if clock == "UTC":
        print("Note: the sleep track is on UTC in this file, so the times are UTC. "
              "Use align_to_local_clock.py (or parse with -l) for local times.")
    return r


if __name__ == "__main__":
    main()
