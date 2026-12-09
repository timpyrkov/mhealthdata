# -*- coding: utf-8 -*-
"""
Daily time-zone track and shift to local time.

Every npz carries:

- ``tz``      (N,) int16: offset local − UTC in minutes per day; ``TZ_NONE`` (-1) = unknown
- ``tz_src``  (N,) uint8:  where that day's value came from (``TZ_SRC``)
- ``metadata``: JSON string; ``steps_clock``, ``sleep_clock``, ``bpm_clock`` are "UTC" or "Local"

:func:`localize` moves every UTC track to local time, guessing unknown days from
the nearest observed day, and flags those days ``guessed``.
"""

import json
import datetime as dt
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np

from mhealthdata.grid import MIN_PER_DAY, SLEEP_RANK

TZ_NONE = -1  # unknown day; stored like a missing workout. No real offset is -1 minute.

TZ_SRC = {
    "none": 0,      # unknown (tz is TZ_NONE)
    "record": 1,    # offset stamped on the records (Samsung time_offset)
    "tag": 2,       # phone time-zone setting in metadata (Apple Health HKTimeZone)
    "gps": 3,       # coordinates -> zone
    "export": 4,    # export's own offset, export day only (Apple Health)
    "aligned": 5,   # local and UTC tracks aligned (Fitbit nights, or tz_fix)
    "file": 6,      # user time-zone file
    "guessed": 7,   # filled by localize(), no observation that day
}
TRACKS = ("steps", "sleep", "bpm")

_zone_cache = {}


def zone(name):
    """ZoneInfo or None for unknown names.

    Parameters
    ----------
    name : str
        IANA zone name.

    Returns
    -------
    zoneinfo.ZoneInfo or None
    """
    if name not in _zone_cache:
        try:
            _zone_cache[name] = ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError, TypeError):
            _zone_cache[name] = None
    return _zone_cache[name]


def zone_offset(name, day):
    """UTC offset in minutes of zone ``name`` at 12:00 UTC of day ordinal ``day``; None if unknown zone.

    Parameters
    ----------
    name : str
        IANA zone name.
    day : int
        Day ordinal. The offset is taken at 12:00 UTC.

    Returns
    -------
    int or None
        Minutes, local minus UTC. None when the zone is unknown.
    """
    z = zone(name)
    if z is None:
        return None
    t = dt.datetime.fromordinal(int(day)).replace(hour=12, tzinfo=dt.timezone.utc)
    return int(t.astimezone(z).utcoffset().total_seconds() // 60)


def empty_tz(n):
    """An unknown offset for each day, and a zero source code.

    Parameters
    ----------
    n : int
        Number of days.

    Returns
    -------
    tuple of ndarray
        ``tz`` int16, filled with ``TZ_NONE``, and ``tz_src`` uint8 zeros.
    """
    return np.full(n, TZ_NONE, np.int16), np.zeros(n, np.uint8)


def as_tz(tz):
    """Copy ``tz`` as int16 minutes. A floating NaN becomes ``TZ_NONE``.

    Parameters
    ----------
    tz : array_like
        Offsets in minutes. A floating NaN becomes ``TZ_NONE``.

    Returns
    -------
    ndarray of int16
    """
    a = np.asarray(tz)
    if np.issubdtype(a.dtype, np.floating):
        out = np.full(a.shape, TZ_NONE, np.int16)
        ok = np.isfinite(a)
        out[ok] = np.rint(a[ok])
        return out
    return np.array(a, np.int16, copy=True)


def set_evidence(tz, tz_src, idate, values, kind, override=False):
    """
    Write observed offsets into ``tz``/``tz_src`` (in place).

    Parameters
    ----------
    values : dict
        day ordinal -> offset in minutes
    kind : str
        Key of ``TZ_SRC``.
    override : bool, default False
        Replace days that already have a value. By default only empty days are filled,
        so evidence must be applied best-first.
    """
    code = TZ_SRC[kind]
    i0 = int(idate[0])
    for day, off in values.items():
        i = int(day) - i0
        if 0 <= i < len(tz) and off is not None and (override or tz_src[i] == 0):
            tz[i] = off
            tz_src[i] = code
    return tz, tz_src


def offsets_from_zone_counts(zone_counts):
    """{day: Counter(zone name -> n)} -> {day: offset minutes} using the most frequent known zone.

    Parameters
    ----------
    zone_counts : dict
        Day ordinal to a counter of zone names.

    Returns
    -------
    dict
        Day ordinal to offset in minutes, using the most frequent known zone.
    """
    out = {}
    for day, cnt in zone_counts.items():
        for name, _ in cnt.most_common():
            off = zone_offset(name, day)
            if off is not None:
                out[day] = off
                break
    return out


# ----------------------------------------------------------------------------
# User time-zone file (motionscope_locations_v1)
# ----------------------------------------------------------------------------

def load_tz_file(path, idate):
    """Per-day offsets from a ``motionscope_locations_v1`` file: {day ordinal: minutes}.

    Parameters
    ----------
    path : str
        ``motionscope_locations_v1`` JSON file.
    idate : ndarray
        Day ordinals to cover.

    Returns
    -------
    dict
        Day ordinal to offset in minutes.
    """
    return {day: zone_offset(e["tz"], day) for day, e in tz_file_days(path, idate).items()}


def tz_file_days(path, idate):
    """
    Per-day entries of a ``motionscope_locations_v1`` JSON file.

    Rules: ``travels`` win over ``locations``; among overlapping entries of the
    same list the shorter one wins; on equal length the later start wins. If an
    entry has no ``tz`` but has ``lat``/``lon``, the zone is looked up with the
    optional ``timezonefinder`` package.


    Parameters
    ----------
    path : str
        ``motionscope_locations_v1`` JSON file.
    idate : ndarray
        Day ordinals to cover.

    Returns
    -------
    dict
        day ordinal -> entry dict (``tz``, ``country``, ``city``), for days of ``idate`` covered by the file.
    """
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    entries = []
    for prio, key in ((1, "locations"), (2, "travels")):
        for e in d.get(key, []):
            name = e.get("tz") or _zone_from_latlon(e.get("lat"), e.get("lon"))
            if not name or zone(name) is None:
                continue
            a = dt.date.fromisoformat(e["start"]).toordinal()
            b = dt.date.fromisoformat(e["end"]).toordinal() if e.get("end") else int(idate[-1])
            entries.append((prio, -(b - a), a, b, name, e.get("country"), e.get("city")))
    # best entry sorts last, so it overwrites the others
    entries.sort()
    best = {}
    lo, hi = int(idate[0]), int(idate[-1])
    for prio, _, a, b, name, country, city in entries:
        for day in range(max(a, lo), min(b, hi) + 1):
            best[day] = {"tz": name, "country": country, "city": city}
    return best


def _zone_from_latlon(lat, lon):
    """Zone name at this point, or None when the coordinates or timezonefinder are missing."""
    if lat is None or lon is None:
        return None
    try:
        from timezonefinder import TimezoneFinder
    except ImportError:
        return None
    return TimezoneFinder().timezone_at(lat=lat, lng=lon)


# ----------------------------------------------------------------------------
# Shift to local time
# ----------------------------------------------------------------------------

def fill_nearest(tz, tz_src):
    """
    Fill unknown days (``TZ_NONE``) with the nearest observed day's offset (earlier day wins on a tie).

    Returns new arrays; filled days get ``tz_src = guessed``.

    Parameters
    ----------
    tz, tz_src : ndarray
        Daily offset and its source. Unknown days are ``TZ_NONE``.
    """
    tz = as_tz(tz)
    tz_src = np.array(tz_src, np.uint8)
    if np.all(tz == TZ_NONE):
        raise ValueError("No time-zone evidence at all: cannot localize. Pass -u/--usetzfromfile.")
    miss = np.flatnonzero(tz == TZ_NONE)
    tz[miss] = tz[nearest_known(tz != TZ_NONE)[miss]]
    tz_src[miss] = TZ_SRC["guessed"]
    return tz, tz_src


def nearest_known(known):
    """For every position, the index of the nearest True in ``known`` (earlier wins on a tie).

    Parameters
    ----------
    known : array_like of bool
        True where a value was observed.

    Returns
    -------
    ndarray of int
        For each position, the index of the nearest True. An earlier index wins a tie.
    """
    idx = np.flatnonzero(known)
    pos = np.arange(len(known))
    j = np.searchsorted(idx, pos)
    left = idx[np.clip(j - 1, 0, len(idx) - 1)]
    right = idx[np.clip(j, 0, len(idx) - 1)]
    use_left = (j > 0) & ((j == len(idx)) | (pos - left <= right - pos))
    out = np.where(use_left, left, right)
    out[idx] = idx
    return out


def shift_track(x, offsets, track):
    """
    Move an (N, 1440) UTC track to local time with one offset (minutes) per row.

    Minutes pushed past midnight land in the neighbouring row; minutes pushed off the
    grid are dropped. Where two UTC minutes land on the same local minute (westward
    move, DST fall-back) they are merged: steps summed, bpm averaged, sleep → most
    detailed stage. Local minutes that no UTC minute maps to stay 0.

    Parameters
    ----------
    x : ndarray
        UTC track, shape (N, 1440).
    offsets : array_like
        One local-minus-UTC offset, in minutes, per row.
    track : {"steps", "sleep", "bpm"}
        How two UTC minutes that land on one local minute are merged.

    Returns
    -------
    ndarray
        Local track, same shape and dtype as ``x``; an integer track is clipped to the range of its type.
    """
    N = x.shape[0]
    size = N * MIN_PER_DAY
    src = np.arange(size, dtype=np.int64)
    tgt = src + np.repeat(np.asarray(offsets, np.int64), MIN_PER_DAY)
    flat = x.reshape(-1).astype(np.float64)
    ok = (tgt >= 0) & (tgt < size) & (flat > 0)
    tgt, v = tgt[ok], flat[ok]
    if track == "steps":
        out = np.bincount(tgt, weights=v, minlength=size)
    elif track == "sleep":
        code_rank = np.zeros(256, np.int64)
        for code, rank in SLEEP_RANK.items():
            code_rank[code] = rank * 16 + code
        r = np.zeros(size, np.int64)
        np.maximum.at(r, tgt, code_rank[v.astype(np.int64)])
        out = (r % 16).astype(np.float64)
    else:
        s = np.bincount(tgt, weights=v, minlength=size)
        c = np.bincount(tgt, minlength=size)
        out = np.divide(s, c, out=np.zeros(size), where=c > 0)
    hi = np.iinfo(x.dtype).max if np.issubdtype(x.dtype, np.integer) else 255
    out = np.clip(np.rint(out), 0, hi).reshape(N, MIN_PER_DAY)
    return out.astype(x.dtype)


def localize(data, tz_file=None):
    """
    Put every track of an npz dict on local time.

    The daily ``tz`` on ``data`` is used as it stands. Callers that build an
    export run ``tz_fix`` first (see :func:`mhealthdata.export.build_arrays`)
    and only then call this. A user tz file, when passed, replaces the days it
    covers, and days that are still unknown take the nearest observed offset.

    Parameters
    ----------
    data : dict
        Contents of an mhealthdata npz (``dict(np.load(f))`` works).
    tz_file : str, optional
        ``motionscope_locations_v1`` file. On the days it covers, its offset
        replaces whatever the export observed.

    Returns
    -------
    dict
        New dict: UTC tracks shifted, clock labels in ``metadata`` set to "Local",
        ``tz`` with no unknown days, guessed days flagged ``tz_src = 7``.
    """
    out = dict(data)
    meta = json.loads(str(data["metadata"]))
    tz = as_tz(data["tz"])
    tz_src = np.array(data["tz_src"], np.uint8)
    if tz_file is not None:
        set_evidence(tz, tz_src, data["idate"], load_tz_file(tz_file, data["idate"]), "file",
                     override=True)
    tz, tz_src = fill_nearest(tz, tz_src)
    off = tz.astype(np.int64)
    for track in TRACKS:
        key = track + "_clock"
        if track in data and meta.get(key, "UTC") == "UTC":
            out[track] = shift_track(np.asarray(data[track]), off, track)
            meta[key] = "Local"
    out["metadata"] = np.str_(json.dumps(meta, ensure_ascii=False))
    out["tz"], out["tz_src"] = tz, tz_src
    return out
