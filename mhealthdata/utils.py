# -*- coding: utf-8 -*-
"""Continuous intervals in a one-dimensional track, and heart-rate cleaning."""

import warnings

import numpy as np


def _bridged_runs(mask, tol=0):
    """Start and exclusive end of each True run.

    A gap of at most ``tol`` positions is joined to the runs around it,
    including a short gap at either end of the array.
    """
    m = np.asarray(mask, dtype=bool).ravel()
    n = m.size
    if n == 0:
        return np.empty((0, 2), np.int64)
    delta = np.diff(np.concatenate([
        np.zeros(1, np.int8), m.astype(np.int8), np.zeros(1, np.int8),
    ]))
    starts = np.flatnonzero(delta == 1).astype(np.int64)
    ends = np.flatnonzero(delta == -1).astype(np.int64)
    if tol > 0:
        if starts.size == 0:
            if n <= tol:
                return np.array([[0, n]], np.int64)
            return np.empty((0, 2), np.int64)
        if 0 < starts[0] <= tol:
            starts[0] = 0
        if 0 < n - ends[-1] <= tol:
            ends[-1] = n
        longer = starts[1:] - ends[:-1] > tol
        starts = np.concatenate([starts[:1], starts[1:][longer]])
        ends = np.concatenate([ends[:-1][longer], ends[-1:]])
    if starts.size == 0:
        return np.empty((0, 2), np.int64)
    return np.column_stack([starts, ends])


def find_intervals(x, tol=0, nmin=None, sort=False):
    """
    Finds continuous positive intervals in 1d-array.
    
    Parameters
    ----------
    x : ndarray
        1D array of non-negative numeric values
    tol : int, default 0
        Gap duration tolerance
    nmin : int or None, default None
        Minimal length of intervals
    sort : bool, default False
        If False - keep interval order by index in the array 
        If True - sort descending by interval duration

    Returns
    -------
    ndarray
        2D array - N intervals x 2 indices (start, end)

    """
    assert x.ndim == 1 and not any(x < 0)
    idx = _bridged_runs(np.asarray(x) > 0, tol)
    if nmin is not None:
        duration = np.diff(idx, axis=-1).flatten()
        idx = idx[duration >= nmin]
    if sort:
        duration = np.diff(idx, axis=-1).flatten()
        idx = idx[np.argsort(duration)[::-1]]
    return idx


def fill_gaps(x, gap=None, fill=1):
    """
    Fills zero gaps in 1d-array.
    
    Parameters
    ----------
    x : ndarray
        1D array of non-negative numeric values
    gap : int or None, default None
        Max gap duration (if None - fill all gaps)
    fill : float, default 1
        Value to fill zeros

    Returns
    -------
    ndarray
        1D array - arrray with all gaps <= gap filled

    """
    assert x.ndim == 1 and not any(x < 0)
    x_ = np.copy(x)
    if gap is None:
        x_[~(x > 0)] = fill
    elif gap > 0:
        # Zero runs only. tol=0 leaves a break at the array edge as its own run.
        bounds = _bridged_runs(np.nan_to_num(x) == 0, 0)
        if len(bounds):
            length = bounds[:, 1] - bounds[:, 0]
            bounds = bounds[length <= gap]
            if len(bounds):
                delta = np.zeros(x_.shape[0] + 1, np.int32)
                delta[bounds[:, 0]] += 1
                delta[bounds[:, 1]] -= 1
                x_[np.cumsum(delta[:-1]) > 0] = fill
    return x_


BPM_LOW = 40            # bpm, lower values are not heart rate
BPM_GAP = 30            # minutes, longest gap that is filled
BPM_EDGE = 5            # minutes next to a gap whose median sets the fill level
SPIKE_WINDOW = 31       # minutes, centered window of neighbours
SPIKE_MIN_DEV = 15      # bpm a spike must differ from its neighbours' mean
SPIKE_STD = 4           # and more than this many of their standard deviations
SPIKE_MIN_NEIGHBORS = 4     # neighbours with a sample needed to judge a minute
SPIKE_PASSES = 2


def clean_bpm(bpm, low=BPM_LOW, gap=BPM_GAP, edge=BPM_EDGE):
    """
    Heart rate with too-low values and spikes removed and short gaps filled.

    The grid is read as one continuous minute timeline (rows follow each other),
    and 0 means no sample.

    1. Values below ``low`` become 0.
    2. Spikes become 0: a minute that differs from the mean of the other samples
       in the centered 31-minute window by at least 15 bpm and by more than 4 of
       their standard deviations (at least 4 such samples needed). Two passes.
    3. Gaps of at most ``gap`` minutes are filled. Each side of a gap takes the
       median of the samples within ``edge`` minutes of it, so one odd sample
       next to the gap does not set the level. Between two sides the fill is a
       straight line; a gap at the very start or end of the record is filled
       with its one side's level. Fill levels come from samples only, never
       from filled minutes.

    Parameters
    ----------
    bpm : ndarray
        Heart rate, any shape (usually (N, 1440)). 0 means no sample.
    low : float, default 40
        Lowest heart rate kept, in bpm.
    gap : int, default 30
        Longest gap that is filled, in minutes.
    edge : int, default 5
        Minutes on each side of a gap that set its fill level.

    Returns
    -------
    ndarray
        float64, same shape as ``bpm``; 0 where there is still no value.
    """
    x = np.asarray(bpm, np.float64)
    shape = x.shape
    x = np.where(np.isfinite(x) & (x >= low), x, 0.0).ravel()
    for _ in range(SPIKE_PASSES):
        spikes = _bpm_spikes(x)
        if not spikes.any():
            break
        x[spikes] = 0.0
    return _fill_bpm_gaps(x, gap, edge).reshape(shape)


def _bpm_spikes(x):
    """Minutes far from the mean of the other samples in their centered window."""
    valid = (x > 0).astype(np.float64)
    kernel = np.ones(SPIKE_WINDOW)
    half = SPIKE_WINDOW // 2
    def window(a):
        """Centered window sums, same length as ``a`` even when it is shorter than the window."""
        return np.convolve(a, kernel)[half:half + len(a)]
    n = window(valid) - valid
    s1 = window(x) - x
    s2 = window(x * x) - x * x
    valid = valid > 0
    enough = valid & (n >= SPIKE_MIN_NEIGHBORS)
    mean = np.divide(s1, n, out=np.zeros_like(s1), where=enough)
    var = np.divide(s2, n, out=np.zeros_like(s2), where=enough) - mean ** 2
    dev = np.abs(x - mean)
    return enough & (dev >= SPIKE_MIN_DEV) & (dev > SPIKE_STD * np.sqrt(np.maximum(var, 0)))


def _fill_bpm_gaps(x, gap, edge):
    """Fill zero runs of at most ``gap`` minutes; see :func:`clean_bpm`."""
    n = len(x)
    out = x.copy()
    if not (x > 0).any() or gap <= 0:
        return out
    runs = np.asarray(find_intervals((x == 0).astype(np.int8)), np.int64).reshape(-1, 2)
    if not len(runs):
        return out
    runs = runs[(runs[:, 1] - runs[:, 0]) <= gap]
    if not len(runs):
        return out
    start, end = runs[:, 0], runs[:, 1]
    steps = np.arange(1, edge + 1)
    sample = np.where(x > 0, x, np.nan)
    # samples within `edge` minutes before the gap and after it (NaN off the record or empty)
    before = start[:, None] - steps[None, :]
    after = end[:, None] + steps[None, :] - 1
    lo = np.where(before >= 0, sample[np.clip(before, 0, n - 1)], np.nan)
    hi = np.where(after < n, sample[np.clip(after, 0, n - 1)], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # an all-NaN side is expected
        left = np.nanmedian(lo, 1)
        right = np.nanmedian(hi, 1)
    left = np.where(np.isfinite(left), left, right)           # record start: one side only
    right = np.where(np.isfinite(right), right, left)         # record end
    length = end - start
    gap_id = np.repeat(np.arange(len(start)), length)
    pos = np.arange(length.sum()) - np.repeat(np.cumsum(length) - length, length)   # 0 .. length-1
    frac = (pos + 1) / (length[gap_id] + 1)
    out[np.repeat(start, length) + pos] = left[gap_id] + frac * (right[gap_id] - left[gap_id])
    return out
