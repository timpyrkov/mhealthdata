# -*- coding: utf-8 -*-
"""
Put every minute track of an npz on one clock: UTC or Local.

Rules (the same for both targets):

1. **Clock of each input track.** Per-track ``clocks`` given by the caller win,
   then the ``platform`` layout (:data:`PLATFORM_CLOCKS`), then the file's own
   ``metadata``. With none of them the clock is unknown and the call fails.
2. **Daily offset** ``tz`` (local − UTC), needed only for tracks on the other
   clock: a user time-zone file wins on the days it covers, then the file's own
   ``tz``/``tz_src``, then :func:`mhealthdata.tz_fix.tz_fix` comparing the UTC and
   Local tracks (``tz_src = aligned``). That last source needs both clocks
   among the tracks. Unknown days take the nearest known day (``guessed``).
3. **Moves.** A track on the other clock moves by +tz (to Local) or −tz (to UTC).
   The baseline track never moves; its clock must be the target. Then, unless
   ``drift=False``, sleep is checked against steps and heart rate: a run of days
   moves only when ``tz_fix`` confidently prefers a shift to none (the
   ``TRIP_*`` rules). With steps or heart rate as baseline, sleep moves; with
   sleep as baseline, steps and heart rate move.
4. **Output.** Every track's clock in ``metadata`` is the target; ``platform``
   is set when known. Each track that could move gets ``<track>_shift`` (int16
   minutes per day); a drift-checked track also gets ``<track>_shift_conf``
   (float32, NaN = no evidence). ``tz``/``tz_src`` are written when they were
   used. Daily arrays (rhr, weight, ...) are copied as they are.
"""

import json
import os
from pathlib import Path

import numpy as np

from mhealthdata.export import PLATFORM_LABEL, save_npz
from mhealthdata.tz import (TRACKS, TZ_NONE, TZ_SRC, as_tz, empty_tz, fill_nearest, load_tz_file,
                            set_evidence, shift_track)
from mhealthdata.tz_fix import (FITBIT_CLOCKS, ONE_CLOCK, OFFSETS, SAMSUNG_CLOCKS, _confident,
                                day_costs, tz_fix)

CLOCKS = ("UTC", "Local")
# Raw layout of each platform's export: the clock each minute track is written on.
PLATFORM_CLOCKS = {
    "Fitbit": FITBIT_CLOCKS,
    "SamsungHealth": SAMSUNG_CLOCKS,
    "AppleHealth": ONE_CLOCK,
    "GoogleHealth": ONE_CLOCK,
}
_ALIASES = {"samsung": "SamsungHealth", "apple": "AppleHealth", "google": "GoogleHealth",
            "googlefit": "GoogleHealth", "healthkit": "AppleHealth"}
BASELINE_ORDER = ("steps", "bpm", "sleep")
NEAR_DAYS = 3       # a drift day without evidence takes the nearest fitted day this close, else the main shift


def platform_name(name):
    """Metadata name of a platform ("Fitbit", "SamsungHealth", ...), from any spelling we accept."""
    if name is None:
        return None
    key = str(name).strip().lower().replace(" ", "").replace("_", "")
    for label in PLATFORM_CLOCKS:
        if key == label.lower():
            return label
    if key in PLATFORM_LABEL:
        return PLATFORM_LABEL[key]
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(f"unknown platform {name!r}; use one of {', '.join(PLATFORM_CLOCKS)}")


def resolve_clocks(data, platform=None, clocks=None):
    """Platform name and the clock of each minute track in ``data``.

    ``clocks`` (track -> "UTC"/"Local") wins over ``platform``, which wins over
    the file's ``metadata``.
    """
    meta = _meta(data)
    label = platform_name(platform) if platform else meta.get("platform")
    preset = PLATFORM_CLOCKS.get(platform_name(platform)) if platform else None
    out = {}
    for t in TRACKS:
        if t not in data:
            continue
        c = (clocks or {}).get(t)
        if c is None and preset is not None:
            c = preset[t]
        if c is None:
            c = meta.get(t + "_clock")
        if c is None:
            raise ValueError(f"clock of {t} unknown: the file has no metadata; pass a platform or the clock")
        c = _clock_name(c)
        out[t] = c
    return label, out


def align_clock(data, target, platform=None, clocks=None, baseline=None, tz_file=None, drift=True):
    """
    Copy of an npz dict with every minute track on the ``target`` clock.

    Parameters
    ----------
    data : dict
        Contents of an mhealthdata npz (``dict(np.load(f))`` works).
    target : {"UTC", "Local"}
        Clock of every track afterwards.
    platform : str, optional
        Layout of the input ("Fitbit", "SamsungHealth", "AppleHealth",
        "GoogleHealth"); replaces the platform in ``metadata``.
    clocks : dict, optional
        Track -> "UTC"/"Local"; replaces the platform layout for those tracks.
    baseline : {"steps", "sleep", "bpm"}, optional
        Track that never moves; its clock must be ``target``. Default: the first
        of steps, bpm, sleep on the target clock.
    tz_file : str, optional
        ``motionscope_locations_v1`` file; its offset wins on the days it covers.
    drift : bool, default True
        Check sleep against steps and heart rate once all are on one clock.

    Returns
    -------
    tuple
        The new dict, and a dict describing what moved (for a summary line).
    """
    target = _clock_name(target)
    label, clock = resolve_clocks(data, platform, clocks)
    tracks = list(clock)
    if not tracks:
        raise ValueError("no steps, sleep or bpm to align")
    baseline = _baseline(clock, target, baseline)
    n = len(data["idate"])
    out = dict(data)
    info = {"days": n, "baseline": baseline, "tz": "", "moved": {}, "rejected": 0}
    shift = {}

    off_clock = [t for t in tracks if clock[t] != target]
    if off_clock:
        tz, tz_src, source = _daily_tz(data, clock, tz_file)
        info["tz"] = source
        sign = 1 if target == "Local" else -1
        move = sign * tz.astype(np.int64)
        for t in off_clock:
            out[t] = shift_track(np.asarray(data[t]), move, t)
            shift[t] = move.copy()
        out["tz"], out["tz_src"] = tz, tz_src

    if drift and "sleep" in out and ("steps" in out or "bpm" in out):
        d, conf, rejected = drift_shift(out.get("steps"), out["sleep"], out.get("bpm"))
        info["rejected"] = rejected
        movers = ["steps", "bpm"] if baseline == "sleep" else ["sleep"]
        sign = 1 if baseline == "sleep" else -1
        for t in movers:
            if t not in out:
                continue
            if d.any():
                out[t] = shift_track(np.asarray(out[t]), sign * d, t)
            shift[t] = shift.get(t, np.zeros(n, np.int64)) + sign * d
            out[t + "_shift_conf"] = conf.astype(np.float32)

    for t, s in shift.items():
        out[t + "_shift"] = s.astype(np.int16)
        info["moved"][t] = int((s != 0).sum())
    meta = _meta(data)
    if label:
        meta["platform"] = label
    for t in tracks:
        meta[t + "_clock"] = target
    out["metadata"] = np.str_(json.dumps(meta, ensure_ascii=False))
    return out, info


def align_file(src, dest, target, **kwargs):
    """Align one npz file into ``dest`` (a file, or an existing folder) and return a summary line.

    ``dest`` may not be ``src``. The file is written through a temporary name, so
    a stopped run leaves no half-written npz. ``kwargs`` go to :func:`align_clock`.
    """
    src = Path(src).expanduser()
    dest = Path(dest).expanduser()
    if dest.is_dir():
        dest = dest / src.name
    if not src.is_file():
        raise ValueError(f"{src} is not a file")
    if dest.resolve() == src.resolve():
        raise ValueError(f"refusing to overwrite {src}; pass a different -o")
    with np.load(src, allow_pickle=False) as raw:
        data = {k: np.array(raw[k]) for k in raw.files}
    out, info = align_clock(data, target, **kwargs)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp.npz")
    save_npz(tmp, out)
    os.replace(tmp, dest)
    return dest, summary_line(dest, info, target)


def summary_line(dest, info, target):
    """One printed line: where the file went and what moved."""
    parts = [f"{dest}", f"{info['days']} days -> {target}", f"baseline {info['baseline']}"]
    if info["tz"]:
        parts.append(f"tz from {info['tz']}")
    moved = ", ".join(f"{t} moved on {k} days" for t, k in info["moved"].items()) or "nothing moved"
    parts.append(moved)
    if info["rejected"]:
        parts.append(f"{info['rejected']} doubtful runs left in place")
    return "  ".join(parts)


def drift_shift(steps, sleep, bpm):
    """Minutes sleep is ahead of steps / heart rate on each day, when all are meant to share one clock.

    A run of days with a shift other than 0 is kept only when it beats no shift
    with the rule ``tz_fix`` uses for trips (``TRIP_MARGIN`` in total, ``TRIP_AGREE``
    of its days, ``TRIP_DAYS`` days, ``TRIP_DENSITY`` of its span). Days without
    evidence take the nearest fitted day within ``NEAR_DAYS`` days, otherwise the
    record's main shift.

    Returns
    -------
    tuple
        Shift (int64 minutes per day), confidence (NaN = no evidence), runs rejected.
    """
    n = len(sleep)
    c = FITBIT_CLOCKS           # sleep on its own clock: the offset found is sleep − steps
    args = (steps, sleep, bpm, c["steps"], c["sleep"], c["bpm"])
    hat, conf = tz_fix(*args)
    known = np.flatnonzero(np.isfinite(hat))
    if not len(known):
        return np.zeros(n, np.int64), conf, 0
    cost, _ = day_costs(*args)
    i0 = int(np.argmin(np.abs(OFFSETS)))
    shift = np.rint(hat[known]).astype(np.int64)
    rejected = 0
    cut = np.flatnonzero(np.diff(shift)) + 1
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(shift)]):
        if shift[a] == 0:
            continue
        k = int(np.argmin(np.abs(OFFSETS - shift[a])))
        ok, _ = _confident(cost[known[a:b], i0] - cost[known[a:b], k], known[b - 1] - known[a] + 1)
        if not ok:
            shift[a:b] = 0
            rejected += 1
    values, counts = np.unique(shift, return_counts=True)
    out = np.full(n, int(values[np.argmax(counts)]), np.int64)
    day = np.arange(n)
    pos = np.searchsorted(known, day)
    after = known[np.clip(pos, 0, len(known) - 1)]
    before = known[np.clip(pos - 1, 0, len(known) - 1)]
    near = np.where(np.abs(before - day) <= np.abs(after - day), before, after)
    close = np.abs(near - day) <= NEAR_DAYS
    lookup = np.zeros(n, np.int64)
    lookup[known] = shift
    out[close] = lookup[near[close]]
    out[known] = shift
    return out, conf, rejected


def _daily_tz(data, clock, tz_file):
    """tz, tz_src with no unknown day, and a word on where they came from."""
    n = len(data["idate"])
    source = []
    tz = as_tz(data["tz"]) if "tz" in data else None
    if tz is not None and np.any(tz != TZ_NONE):
        tz_src = np.array(data["tz_src"], np.uint8) if "tz_src" in data else np.full(n, TZ_SRC["aligned"], np.uint8)
        tz_src[tz == TZ_NONE] = 0
        source.append("file tz")
    elif len(set(clock.values())) == 2:
        tz, tz_src = empty_tz(n)
        args = [data.get(t) if t in clock else None for t in TRACKS]
        hat, _ = tz_fix(*args, *[clock.get(t, "UTC") for t in TRACKS])
        ok = np.isfinite(hat)
        tz[ok] = np.rint(hat[ok])
        tz_src[ok] = TZ_SRC["aligned"]
        source.append("tz_fix")
    else:
        tz, tz_src = empty_tz(n)
    if tz_file is not None:
        set_evidence(tz, tz_src, data["idate"], load_tz_file(tz_file, data["idate"]), "file", override=True)
        source.append("-u file")
    if np.all(tz == TZ_NONE):
        raise ValueError("no time-zone evidence: the tracks share one clock and the file has no tz; "
                         "pass a time-zone file (-u)")
    tz, tz_src = fill_nearest(tz, tz_src)
    return tz, tz_src, " + ".join(source)


def _baseline(clock, target, baseline):
    """The track that never moves."""
    if baseline is not None:
        if baseline not in clock:
            raise ValueError(f"baseline {baseline} is not in the file")
        if clock[baseline] != target:
            raise ValueError(f"baseline {baseline} is on {clock[baseline]}, not {target}; "
                             f"pick a track on the {target} clock")
        return baseline
    for t in BASELINE_ORDER:
        if clock.get(t) == target:
            return t
    return next(t for t in BASELINE_ORDER if t in clock)   # nothing on the target yet: all move by tz


def _clock_name(c):
    for name in CLOCKS:
        if str(c).strip().lower() == name.lower():
            return name
    raise ValueError(f"clock must be UTC or Local, not {c!r}")


def _meta(data):
    return json.loads(str(data["metadata"])) if "metadata" in data else {}
