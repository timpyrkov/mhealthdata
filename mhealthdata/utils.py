# -*- coding: utf-8 -*-
"""Helpers used by the examples notebook."""

import datetime

import numpy as np


def find_intervals(x, tol=0, nmin=None, sort=False):
    """
    Start and end index of each continuous positive stretch in a 1D array.

    The end index is exclusive. ``tol`` joins stretches separated by at most
    that many zeros. ``nmin`` drops shorter stretches. ``sort=True`` orders
    them by duration, longest first.

    Parameters
    ----------
    x : array_like
        1D array of non-negative values. Zero is a gap.
    tol : int, default 0
        Longest run of zeros that still counts as one stretch.
    nmin : int or None, default None
        Minimum length kept.
    sort : bool, default False
        Order by duration instead of by position.

    Returns
    -------
    ndarray of int64, shape (N, 2)
    """
    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError("x must be 1-dimensional")
    values = np.asarray(x, dtype=float)
    if np.any(values < 0):
        raise ValueError("x must be non-negative")
    positive = np.nan_to_num(values, nan=0.0) > 0
    if tol and tol > 0:
        for i0, i1 in _bounds(~positive):
            if i1 - i0 <= tol:
                positive[i0:i1] = True
    idx = _bounds(positive)
    if nmin is not None and len(idx):
        idx = idx[(idx[:, 1] - idx[:, 0]) >= nmin]
    if sort and len(idx):
        idx = idx[np.argsort(idx[:, 1] - idx[:, 0])[::-1]]
    return idx


def xticks_hours(dt=1, mode="24h", ax=None, **kwargs):
    """
    Hour ticks for one day, with the x axis in minutes from midnight (0–1440).

    Parameters
    ----------
    dt : int, default 1
        Hours between ticks.
    mode : {"24h", "12h"}, default "24h"
        ``12h`` labels look like ``03 PM``.
    ax : matplotlib Axes, optional
        Current axes when omitted.
    """
    import matplotlib.pyplot as plt
    if ax is None:
        ax = plt.gca()
    hours = np.arange(0, 25, dt)
    if str(mode).upper() == "12H":
        labels = [
            datetime.datetime.strptime(str(int(h) % 24), "%H").strftime("%I %p").upper()
            for h in hours
        ]
    else:
        labels = [str(int(h)) for h in hours]
    ax.set_xticks(hours * 60)
    ax.set_xticklabels(labels, **kwargs)
    return ax


def xticks_dates(idate, mode="day", ax=None, **kwargs):
    """
    Date ticks for an array of ordinal days (1 January of year 1 is day 1).

    Parameters
    ----------
    idate : array_like
        Ordinal days, one per plotted x position. The tick positions are these
        ordinals, so the x axis must be ``idate`` itself.
    mode : {"day", "week", "fortnight", "month", "year"}, default "day"
        Which days get a label. ``week`` keeps Mondays.
    ax : matplotlib Axes, optional
        Current axes when omitted.
    """
    import matplotlib.pyplot as plt
    modes = {
        "day": lambda d: True,
        "week": lambda d: d.isoweekday() == 1,
        "fortnight": lambda d: d.day in (1, 15),
        "month": lambda d: d.day == 1,
        "year": lambda d: d.month == 1 and d.day == 1,
    }
    if mode not in modes:
        raise ValueError(f"mode must be one of {', '.join(modes)}, got {mode!r}")
    if ax is None:
        ax = plt.gca()
    days = np.asarray(idate)
    keep = [modes[mode](datetime.date.fromordinal(int(d))) for d in days]
    ticks = days[np.asarray(keep, dtype=bool)]
    labels = [datetime.date.fromordinal(int(d)).isoformat() for d in ticks]
    kwargs.setdefault("rotation", 45)
    kwargs.setdefault("ha", "right")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, **kwargs)
    return ax


def _bounds(mask):
    """Start and exclusive end of each True run. Shape (N, 2), empty when none."""
    mask = np.asarray(mask, dtype=bool)
    change = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
    start = np.flatnonzero(change == 1)
    end = np.flatnonzero(change == -1)
    if len(start) == 0:
        return np.zeros((0, 2), np.int64)
    return np.column_stack((start, end)).astype(np.int64)
