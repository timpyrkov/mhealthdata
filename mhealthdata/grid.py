# -*- coding: utf-8 -*-
"""
Platform-independent minute grid: date range and record -> (N, 1440) rendering.

Records are given as UTC seconds ``t0``/``t1`` (or local-clock seconds for
tracks stored on the local clock: the arithmetic is the same).
"""

import datetime as dt

import numpy as np

MIN_PER_DAY = 1440
SEC_PER_DAY = 86400
# Unix epoch as a proleptic Gregorian ordinal (date.toordinal())
EPOCH_ORDINAL = dt.date(1970, 1, 1).toordinal()
# Storage types for steps, bpm, rhr, hrv and weight. sleep codes (0-7) are always uint8.
UINT_TYPES = ("uint8", "uint16")

# Most detailed sleep stage wins when records overlap:
# deep/rem/light > asleep > awake > in bed (no_stage) > no_sleep
SLEEP_RANK = {0: 0, 2: 1, 1: 2, 6: 3, 4: 4, 5: 5, 3: 5, 7: 5}
# rank * 16 + code: max() picks the most detailed stage and "% 16" gives the code back
_CODE_RANK = np.zeros(256, np.uint16)
for _code, _rank in SLEEP_RANK.items():
    _CODE_RANK[_code] = _rank * 16 + _code


def seconds_to_ordinal(t):
    """UTC seconds -> day ordinal (date.toordinal()).

    Parameters
    ----------
    t : array_like
        UTC seconds.

    Returns
    -------
    ndarray of int64
        Day ordinals (``date.toordinal()``).
    """
    return np.floor_divide(np.asarray(t, np.int64), SEC_PER_DAY) + EPOCH_ORDINAL


def make_idate(first_day, last_day, margin=1):
    """
    Whole-week day grid.

    Parameters
    ----------
    first_day, last_day : int
        Ordinals of the first and last day with data.
    margin : int, default 1
        Extra days on both sides before padding to weeks, so that a later
        shift to local time (up to ±14 h) never pushes data off the grid.

    Returns
    -------
    ndarray of int64
        Ordinals from a Monday to a Sunday; ``len % 7 == 0``.
    """
    a = int(first_day) - margin
    b = int(last_day) + margin
    a -= dt.date.fromordinal(a).weekday()          # back to Monday
    b += 6 - dt.date.fromordinal(b).weekday()      # forward to Sunday
    return np.arange(a, b + 1, dtype=np.int64)


def _expand(m0, n):
    """Minute intervals [m0, m0 + n) -> (minute index, record index)."""
    n = n.astype(np.int64)
    total = int(n.sum())
    rec = np.repeat(np.arange(len(m0)), n)
    start = np.repeat(np.cumsum(n) - n, n)
    minute = np.repeat(m0, n) + (np.arange(total, dtype=np.int64) - start)
    return minute, rec


def _minutes(t0, t1, idate, max_minutes):
    """Records -> minute offsets on the grid and their lengths (clipped to the grid)."""
    base = (int(idate[0]) - EPOCH_ORDINAL) * MIN_PER_DAY
    m0 = np.floor_divide(t0, 60) - base
    m1 = -np.floor_divide(-t1, 60) - base                    # ceil
    m1 = np.maximum(m1, m0 + 1)
    n = np.minimum(m1 - m0, max_minutes)
    size = len(idate) * MIN_PER_DAY
    lo = np.clip(m0, 0, size)
    hi = np.clip(m0 + n, 0, size)
    return m0, n, lo, hi, size


def render(track, t0, t1, value, src, idate, max_minutes=MIN_PER_DAY):
    """
    Render records of one track (possibly from several sources) into an (N, 1440) float array.

    Overlap rules:
    - steps: each record's count is spread evenly over its minutes; summed within a
      source, then the **maximum across sources** (iPhone + Watch are not double counted)
    - bpm: **mean** of all records covering the minute
    - sleep: the **most detailed stage** covering the minute

    Records longer than ``max_minutes`` are cut to that length.


    Parameters
    ----------
    track : {"steps", "sleep", "bpm"}
        Which overlap rule to use.
    t0, t1 : ndarray
        Record start and end, in seconds on the track's clock.
    value : ndarray
        Record value. Sleep values are stage codes.
    src : ndarray
        Source index of each record.
    idate : ndarray
        Day ordinals of the grid.
    max_minutes : int, default 1440
        Longer records are cut to this many minutes.

    Returns
    -------
    ndarray
        Shape (N, 1440), float32. 0 means no data.

    Returns
    -------
    ndarray (N, 1440) float32; 0 = no data
    """
    t0 = np.asarray(t0, np.int64)
    t1 = np.asarray(t1, np.int64)
    value = np.asarray(value, np.float64)
    src = np.asarray(src)
    N = len(idate)
    if len(t0) == 0:
        return np.zeros((N, MIN_PER_DAY), np.float32)
    m0, n, lo, hi, size = _minutes(t0, t1, idate, max_minutes)
    keep = hi > lo
    if track == "steps":
        per_min = value / n
        out = np.zeros(size, np.float64)
        for s in np.unique(src[keep]):
            k = keep & (src == s)
            minute, rec = _expand(lo[k], hi[k] - lo[k])
            out = np.maximum(out, np.bincount(minute, weights=per_min[k][rec], minlength=size))
        # round so that running totals are kept: fractional steps are carried to the next minute
        out = np.diff(np.rint(np.cumsum(out)), prepend=0.0)
    elif track == "sleep":
        minute, rec = _expand(lo[keep], hi[keep] - lo[keep])
        rank = np.zeros(size, np.uint16)
        np.maximum.at(rank, minute, _CODE_RANK[value[keep].astype(np.int64)][rec])
        out = (rank % 16).astype(np.float64)
    else:  # rate: bpm and alike
        minute, rec = _expand(lo[keep], hi[keep] - lo[keep])
        s = np.bincount(minute, weights=value[keep][rec], minlength=size)
        c = np.bincount(minute, minlength=size)
        out = np.divide(s, c, out=np.zeros(size), where=c > 0)
    return out.reshape(N, MIN_PER_DAY).astype(np.float32)


def daily(t0, value, idate):
    """
    Daily values (weight, resting HR, HRV): median per day of ``t0``.


    Parameters
    ----------
    t0 : ndarray
        Sample time, in seconds.
    value : ndarray
        Sample value.
    idate : ndarray
        Day ordinals of the grid.

    Returns
    -------
    ndarray (N,) float32; NaN = no data
    """
    N = len(idate)
    out = np.full(N, np.nan, np.float32)
    if len(t0) == 0:
        return out
    d = seconds_to_ordinal(t0) - idate[0]
    ok = (d >= 0) & (d < N)
    d, v = d[ok], np.asarray(value, np.float64)[ok]
    if len(d) == 0:
        return out
    order = np.lexsort((v, d))
    d, v = d[order], v[order]
    days, start, count = np.unique(d, return_index=True, return_counts=True)
    lo = v[start + (count - 1) // 2]
    hi = v[start + count // 2]
    out[days] = (lo + hi) / 2
    return out


def uint_dtype(dtype):
    """Storage type of the value tracks: ``"uint8"`` or ``"uint16"``.

    Parameters
    ----------
    dtype : str or numpy dtype
        ``"uint8"`` (values 0-255) or ``"uint16"`` (values 0-65535).

    Returns
    -------
    numpy.dtype

    Raises
    ------
    ValueError
        For any other type.
    """
    try:
        d = np.dtype(dtype)
    except TypeError:
        d = None
    if d is None or d.name not in UINT_TYPES:
        raise ValueError(f"dtype must be one of {UINT_TYPES}, not {dtype!r}")
    return d


def to_uint(x, dtype="uint8"):
    """Round and clip to the range of ``dtype``; NaN -> 0 (= no data).

    Parameters
    ----------
    x : array_like
        Numeric values. NaN becomes 0.
    dtype : {"uint8", "uint16"}, default "uint8"
        Output type. Values are clipped to 0-255 or 0-65535.

    Returns
    -------
    ndarray of ``dtype``
    """
    d = uint_dtype(dtype)
    x = np.nan_to_num(np.asarray(x, np.float64), nan=0.0)
    return np.clip(np.rint(x), 0, np.iinfo(d).max).astype(d)
