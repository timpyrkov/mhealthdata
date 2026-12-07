#!/usr/bin/env python3
"""Find continuous intervals in one track of an npz file.

example: python scripts/find_intervals.py -i Wearable.npz -o sleep.csv -t sleep --tol 60 --nmin 90 -l
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from mhealthdata.utils import fill_gaps, find_intervals

_WEEK = 7 * 1440  # minute-points in one week


def main(argv=None):
    """Write intervals of one track to csv.

    Parameters
    ----------
    argv : list of str, optional
        Arguments, without the program name. The command line is used when omitted.

    Returns
    -------
    pathlib.Path
        The csv that was written.
    """
    a = parser().parse_args(argv)
    src = Path(a.input).expanduser()
    if not src.is_file():
        raise SystemExit(f"{src} is not a file")
    x = _load_track(src, a.track).ravel()
    if len(x) % _WEEK != 0:
        raise SystemExit(f"{src} {a.track} does not cover a whole number of weeks")
    if a.loop:
        idx = loop_intervals(x, tol=a.tol, nmin=a.nmin, sort=a.sort, gap=a.gap, fill=a.fill)
    else:
        if a.gap is not None:
            x = fill_gaps(x, gap=a.gap, fill=a.fill)
        idx = find_intervals(x, tol=a.tol, nmin=a.nmin, sort=a.sort)
    dest = Path(a.out).expanduser() if a.out else Path.cwd() / f"{src.stem}_{a.track}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(dest, idx)
    print(f"{dest}  {len(idx)} intervals")
    return dest


def parser():
    """Command-line parser: npz in, csv out, and the interval parameters.

    Returns
    -------
    argparse.ArgumentParser
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input", required=True, help="an mhealthdata npz file")
    p.add_argument("-o", "--out", default="",
                   help="output csv path (default: <stem>_<track>.csv in the current directory)")
    p.add_argument("-t", "--track", choices=("steps", "sleep"), default="steps",
                   help="track passed to find_intervals; sleep keeps every recorded stage (default: steps)")
    p.add_argument("--tol", type=int, default=0,
                   help="find_intervals gap tolerance, in minutes (default: 0)")
    p.add_argument("--nmin", type=_optional_int, default=None,
                   help="find_intervals minimum length, in minutes; none keeps every interval (default: none)")
    p.add_argument("--sort", action="store_true",
                   help="sort intervals by duration, longest first (default: off)")
    p.add_argument("--gap", type=_optional_int, default=None,
                   help="fill_gaps maximum gap, in minutes; none skips this step (default: none)")
    p.add_argument("--fill", type=float, default=1,
                   help="fill_gaps value written into filled gaps (default: 1)")
    p.add_argument("-l", "--loop", action="store_true",
                   help="pad two days on each side from the track itself, then keep one copy of a night that crosses the join (default: off)")
    return p


def loop_intervals(x, tol=0, nmin=None, sort=False, gap=None, fill=1):
    """Find intervals on a track padded with two of its own days at each end.

    The pad is the last two days in front and the first two days after, so a
    bout that crosses the join is continuous. Indexes are then shifted back:
    0 is the first minute of the original track. A start before 0 and an end
    past the track are kept. The same bout is found at both joins; only the
    earlier copy is kept.

    Parameters
    ----------
    x : ndarray
        One track, one value per minute.
    tol : int, default 0
        Gap duration passed to :func:`mhealthdata.find_intervals`.
    nmin : int or None, default None
        Minimum interval length, in minutes.
    sort : bool, default False
        Sort by duration, longest first.
    gap : int or None, default None
        Passed to :func:`mhealthdata.fill_gaps` when it is a number.
    fill : float, default 1
        Value written into those gaps.

    Returns
    -------
    ndarray
        Shape (N, 2), start and end indexes.
    """
    pad = 2 * 1440
    n = len(x)
    looped = np.concatenate([x[-pad:], x, x[:pad]])
    if gap is not None:
        looped = fill_gaps(looped, gap=gap, fill=fill)
    found = np.asarray(find_intervals(looped, tol=tol, nmin=nmin, sort=False), np.int64)
    if found.size == 0:
        return found.reshape(0, 2)
    found = found - pad
    kept = [(int(s), int(e)) for s, e in found if _edge_in_track(int(s), int(e), n)]
    # The later copy sits exactly one track length after the earlier one.
    have = set(kept)
    chosen = [(s, e) for s, e in kept if (s - n, e - n) not in have]
    if sort:
        chosen.sort(key=lambda iv: iv[1] - iv[0], reverse=True)
    else:
        chosen.sort(key=lambda iv: iv[0])
    if not chosen:
        return np.zeros((0, 2), np.int64)
    return np.array(chosen, np.int64)


def _edge_in_track(start, end, n):
    """True when the start or the end lies on the original track."""
    return (0 <= start < n) or (0 < end <= n)


def _optional_int(text):
    """An integer, or none."""
    if text is None or str(text).strip().lower() in {"", "none"}:
        return None
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("use an integer or none")


def _load_track(path, track):
    """The minute grid. For sleep, every recorded stage is positive and an empty minute is a gap."""
    with np.load(path, allow_pickle=False) as raw:
        if "idate" not in raw.files or track not in raw.files:
            missing = "idate" if "idate" not in raw.files else track
            raise SystemExit(f"{path} has no {missing} array")
        values = np.asarray(raw[track])
    if values.ndim != 2 or values.shape[1] != 1440:
        raise SystemExit(f"{path} {track} is not a minute-by-day grid")
    if track == "sleep":
        values = (values > 0).astype(np.uint8)
    return values


def _write_csv(path, idx):
    """Two integer columns, start then end. One interval per row. No header."""
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        for start, end in np.asarray(idx, np.int64):
            w.writerow([int(start), int(end)])


if __name__ == "__main__":
    main()
