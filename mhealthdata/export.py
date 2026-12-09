# -*- coding: utf-8 -*-
"""
Platform-neutral writer: parsed export -> npz files.

A parsed export (Apple Health, Samsung Health, Fitbit, Google Health) provides:

- ``platform``: "applehealth", "samsunghealth", "fitbit", "googlehealth"
  (written in metadata as AppleHealth, SamsungHealth, Fitbit, GoogleHealth)
- ``records``: track -> dict of numpy columns ``t0``, ``t1`` (int64 seconds), ``value``, ``src``
  for tracks steps, sleep, bpm, rhr, hrv, weight (and height)
- ``clocks``: track -> "UTC" or "Local" (the clock of ``t0``/``t1`` for minute tracks)
- ``sources``: list of dicts with at least ``source``, ``cls`` (mobile/wearable/mobapp), ``dev`` and ``n``
- ``tz_evidence``: list of ``(kind, {day ordinal: offset minutes})``, best first
- ``userdata``: dict (``dob``, ``sex``, ``height_cm`` …), ``warnings``: list, ``run_info``: dict
- ``workout_rows(idate, tz, tz_src)`` and ``day_places(idate, tz, tz_src, tz_file)``: callables or None
"""

import os
import json
import time
import datetime as dt
from collections import Counter, defaultdict

import numpy as np

from mhealthdata import grid, tz as tzm
from mhealthdata.tz_fix import FAR, STAMP_SRC, timestamp_offsets, tz_fix

MINUTE_TRACKS = ("steps", "sleep", "bpm")
DAILY_TRACKS = ("weight", "rhr", "hrv")
GROUPS = ("All", "Mobile", "Wearable", "Mobapp")
# Order of arrays inside every npz. A track is omitted when that device has none.
# metadata is one JSON string. workout is minutes past local midnight, -1 = no workout that day.
NPZ_KEYS = ("idate", "steps", "sleep", "bpm", "rhr", "hrv", "weight", "workout", "location", "tz", "tz_src", "metadata")
_WALK = {"walk", "walking"}
META_FIELDS = ("platform", "device", "steps_clock", "sleep_clock", "bpm_clock", "dob", "sex", "height_cm")
# Internal platform id -> the name stored in metadata.
PLATFORM_LABEL = {
    "fitbit": "Fitbit",
    "applehealth": "AppleHealth",
    "samsunghealth": "SamsungHealth",
    "googlehealth": "GoogleHealth",
}


class Export:
    """
    Parsed export of any platform, as returned by each reader's ``parse_export``.

    Parameters
    ----------
    platform : str, optional
        "applehealth", "samsunghealth", "fitbit" or "googlehealth".
    clocks : dict, optional
        Track -> "UTC" or "Local".

    Attributes
    ----------
    records : dict
        track -> dict of numpy columns ``t0``, ``t1`` (int64 seconds),
        ``value`` (float32; sleep: stage code), ``src`` (int32 index into ``sources``).
    sources : list of dict
        One entry per data source: keys ``source``, ``device``, ``manufacturer``, ``model``,
        ``n`` (record counts per track), and ``cls`` / ``dev`` once classified.
    tz_tags : dict
        UTC day ordinal -> Counter of HKTimeZone names seen on records starting that day (Apple Health).
    workouts : list of dict
        Raw workout attributes plus HKTimeZone and route file name, if any.
    userdata : dict
        Date of birth, sex, export date, export offset and so on.
    warnings : list of str
    """

    def __init__(self, platform=None, clocks=None):
        """Start an empty export."""
        self.records = {}
        self.sources = []
        self.tz_tags = defaultdict(Counter)
        self.workouts = []
        self.userdata = {}
        self.warnings = []
        # platform-neutral fields, see the module docstring
        self.platform = platform
        self.clocks = dict(clocks or {})
        self.tz_evidence = []
        self.run_info = {}
        self.workout_rows = None
        self.day_places = None


class SourceIndex:
    """
    Key -> source index, creating one :attr:`Export.sources` entry per new key.

    Subclasses implement :meth:`_new`, which builds the entry for a key; its
    ``n`` record counter is added here.
    """

    def __init__(self):
        """Start with no sources."""
        self.index = {}
        self.list = []

    def get(self, key, *args, **kw):
        """Source index for this key, creating the entry on first use."""
        i = self.index.get(key)
        if i is not None:
            return i
        s = self._new(key, *args, **kw)
        s["n"] = Counter()
        i = self.index[key] = len(self.list)
        self.list.append(s)
        return i

    def _new(self, key, *args, **kw):
        """Source entry for a new key. Each platform implements this."""
        raise NotImplementedError


def load_device_map(device_map):
    """dict, JSON file path or None -> dict.

    Parameters
    ----------
    device_map : dict or str or None
        A mapping, a path to a JSON file, or nothing.

    Returns
    -------
    dict
    """
    if isinstance(device_map, (str, os.PathLike)):
        with open(os.path.expanduser(str(device_map)), encoding="utf-8") as f:
            return json.load(f)
    return device_map or {}


def build_arrays(ex, tz_file=None, names=None, dtype="uint8"):
    """
    Day grid, daily tz track and a lazy generator of npz dicts (one per group and device).

    Time zone is finished here, before any ``-l`` / ``localize`` shift: record
    evidence, then ``tz_fix`` for Fitbit and Samsung Health, then a user tz file if one
    was passed. The minute grids in the yielded dicts are still on the export
    clocks.

    ``names`` (optional) limits the generator to these groups/devices; ``info["devices"]``
    always lists every available name.


    Parameters
    ----------
    ex
        Parsed export.
    tz_file : str, optional
        ``motionscope_locations_v1`` file. On the days it covers, its offset wins.
    names : sequence of str, optional
        Groups and devices to yield. The info dict still lists every available name.
    dtype : {"uint8", "uint16"}, default "uint8"
        Type of steps, bpm, rhr, hrv and weight; values are clipped to its range.
        sleep is always uint8.

    Returns
    -------
    (generator, dict)
        ``(name, data)`` pairs, and an info dict (key ``_tz`` holds ``(idate, tz, tz_src)``
        and must be popped before returning the summary).
    """
    dtype = grid.uint_dtype(dtype)
    info = {"warnings": list(ex.warnings)}
    t0 = [ex.records[k]["t0"] for k in MINUTE_TRACKS if len(ex.records[k]["t0"])]
    t1 = [ex.records[k]["t1"] for k in MINUTE_TRACKS if len(ex.records[k]["t1"])]
    if not t0:
        raise ValueError("No steps, sleep or heart-rate records in this export.")
    first = int(grid.seconds_to_ordinal(min(int(a.min()) for a in t0)))
    last = int(grid.seconds_to_ordinal(max(int(a.max()) - 1 for a in t1)))
    idate = grid.make_idate(first, last)
    info["first_day"] = dt.date.fromordinal(first).isoformat()
    info["last_day"] = dt.date.fromordinal(last).isoformat()
    info["n_days"] = len(idate)

    tz, tz_src = tzm.empty_tz(len(idate))
    for kind, values in ex.tz_evidence:
        tzm.set_evidence(tz, tz_src, idate, values, kind)
    _impute_tz(ex, idate, tz, tz_src)
    if tz_file is not None:
        tzm.set_evidence(tz, tz_src, idate, tzm.load_tz_file(tz_file, idate), "file", override=True)
    info["tz_days_by_source"] = {k: int((tz_src == v).sum()) for k, v in tzm.TZ_SRC.items()}
    info["_tz"] = (idate, tz.copy(), tz_src.copy())

    long_records = {k: int(((ex.records[k]["t1"] - ex.records[k]["t0"]) > 86400).sum()) for k in MINUTE_TRACKS}
    long_records = {k: v for k, v in long_records.items() if v}
    if long_records:
        info["warnings"].append(f"records longer than 24 h cut to 24 h: {long_records}")

    cls = np.array([s["cls"] for s in ex.sources] or [""], dtype=object)
    dev = np.array([s["dev"] for s in ex.sources] or [""], dtype=object)
    selections = {GROUPS[0]: cls != "skip"}
    for g in GROUPS[1:]:
        selections[g] = cls == g.lower()
    for d in sorted(set(dev[cls != "skip"]) - {""}):
        d2 = d + "_device" if d in selections else d
        if d2 != d:
            info["warnings"].append(f"device {d} renamed {d2} (clashes with a group name)")
        selections[d2] = (dev == d) & (cls != "skip")

    if names is not None:
        unknown = [n for n in names if n not in selections]
        if unknown:
            raise KeyError(f"unknown device {unknown}; available: {list(selections)}")

    rows = ex.workout_rows(idate, tz, tz_src) if ex.workout_rows else []
    info["devices"] = [n for n, sel in selections.items() if _keep(ex, sel, n, rows)]
    if names is not None:
        selections = {n: selections[n] for n in names}
    common = {"idate": idate, "tz": tz, "tz_src": tz_src,
              "location": _location_array(ex, idate, tz, tz_src, tz_file)}
    return _iter_arrays(ex, selections, common, idate, rows, force=names is not None, dtype=dtype), info


def metadata_json(fields):
    """
    One JSON object. A key is included only when its value is non-empty.
    ``height_cm`` is omitted when missing, so the text stays strict JSON (no NaN).

    Parameters
    ----------
    fields : dict
        Metadata keys. Empty values are left out.

    Returns
    -------
    numpy.str_
        One JSON object.
    """
    meta = {}
    for k in META_FIELDS:
        v = fields.get(k)
        if v is None or v == "":
            continue
        if k == "height_cm":
            v = float(v)
            if v != v:
                continue
        meta[k] = v
    return np.str_(json.dumps(meta, ensure_ascii=False))


def _is_walk(typ):
    """True when the workout type is a walk."""
    return str(typ or "").strip().lower() in _WALK


def _accept_workout(name, row):
    """True when this workout row belongs on the npz named ``name``."""
    cls = row.get("device_class") or ""
    dev = row.get("device") or ""
    if cls == "skip":
        return False
    if name == GROUPS[0]:
        return True
    if name in GROUPS:
        return cls == name.lower()
    return dev == name or dev + "_device" == name


def _workout_minute(row):
    """Local start (or UTC if local is unknown) -> (day ordinal, minute past midnight)."""
    text = row.get("start_local") or row.get("start_utc") or ""
    if len(text) < 16:
        return None
    day = dt.date.fromisoformat(text[:10]).toordinal()
    return day, int(text[11:13]) * 60 + int(text[14:16])


def _has_values(ex, sel):
    """True when the selection has a positive sample on any track."""
    for k in MINUTE_TRACKS + DAILY_TRACKS:
        r = ex.records[k]
        if len(r["src"]) == 0:
            continue
        m = sel[r["src"]]
        if m.any() and np.any(r["value"][m] > 0):
            return True
    return False


def _has_workout(rows, name):
    """True when the selection has a workout that is not a walk."""
    for row in rows:
        if _is_walk(row.get("type")) or not _accept_workout(name, row):
            continue
        if _workout_minute(row) is not None:
            return True
    return False


def _keep(ex, sel, name, rows):
    """True when this group or device has samples or a workout to write."""
    return _has_values(ex, sel) or _has_workout(rows, name)


def _minute_present(ex, sel):
    """True when this source mask has steps, sleep, or heart rate."""
    if len(sel) == 0:
        return False
    for key in MINUTE_TRACKS:
        record = ex.records[key]
        if len(record["src"]) == 0:
            continue
        chosen = sel[record["src"]]
        if chosen.any() and np.any(record["value"][chosen] > 0):
            return True
    return False


def _tz_source(ex):
    """Wearable when that group has a minute track, otherwise All. None when neither does."""
    classes = np.array([s.get("cls", "") for s in ex.sources] or [""], dtype=object)
    wearable = classes == "wearable"
    if _minute_present(ex, wearable):
        return wearable
    everyone = classes != "skip"
    if _minute_present(ex, everyone):
        return everyone
    return None


def _render_minutes(ex, sel, idate):
    """Minute grids for the tracks this selection actually has."""
    out = {}
    for key in MINUTE_TRACKS:
        record = ex.records[key]
        chosen = sel[record["src"]] if len(record["src"]) else np.zeros(0, bool)
        values = grid.to_uint(grid.render(
            key, record["t0"][chosen], record["t1"][chosen], record["value"][chosen],
            record["src"][chosen], idate))
        if (values > 0).any():
            out[key] = values
    return out


def _impute_tz(ex, idate, tz, tz_src):
    """Fill missing daily offsets on Fitbit and Samsung Health. Timestamps stay unless the searches are much surer."""
    if getattr(ex, "platform", None) not in ("fitbit", "samsunghealth"):
        return
    sel = _tz_source(ex)
    if sel is None:
        return
    tracks = _render_minutes(ex, sel, idate)
    if not tracks:
        return
    clocks = ex.clocks
    hat, _ = tz_fix(
        tracks.get("steps"), tracks.get("sleep"), tracks.get("bpm"),
        clocks.get("steps"), clocks.get("sleep"), clocks.get("bpm"),
        timestamp_offsets(tz, tz_src),
    )
    for i, value in enumerate(hat):
        if not np.isfinite(value):
            continue
        minutes = int(np.rint(value))
        stamped = int(tz[i]) != tzm.TZ_NONE and int(tz_src[i]) in STAMP_SRC
        if stamped and abs(minutes - int(tz[i])) <= FAR:
            continue
        tz[i] = minutes
        tz_src[i] = tzm.TZ_SRC["aligned"]


def _workout_array(rows, name, idate):
    """(N,) int16 minutes past midnight. -1 = no kept workout. None if the device has none at all."""
    n = len(idate)
    i0 = int(idate[0])
    x = np.full(n, -1, np.int16)
    hit = False
    for row in rows:
        if _is_walk(row.get("type")) or not _accept_workout(name, row):
            continue
        when = _workout_minute(row)
        if when is None:
            continue
        day, minute = when
        i = day - i0
        if 0 <= i < n and (x[i] < 0 or minute < int(x[i])):
            x[i] = minute
            hit = True
    return x if hit else None


def _zone_name(name):
    """A zone written like ``Europe/Madrid``. Anything else, including a blank, is dropped."""
    name = str(name or "").strip()
    if "/" not in name or tzm.zone(name) is None:
        return ""
    return name


def _location_array(ex, idate, tz, tz_src, tz_file):
    """(N,) unicode zone names. ``""`` = no place that day. None if the export has none."""
    if not getattr(ex, "day_places", None):
        return None
    places = ex.day_places(idate, tz, tz_src, tz_file) or {}
    out = np.full(len(idate), "", dtype="U64")
    hit = False
    for i, place in places.items():
        name = _zone_name(place[0] if place else "")
        if name and 0 <= int(i) < len(out):
            out[int(i)] = name
            hit = True
    return out if hit else None


def _iter_arrays(ex, selections, common, idate, rows, force=False, dtype="uint8"):
    """Yield ``(name, npz dict)`` for each selected group and device. sleep is uint8, other tracks ``dtype``."""
    u = ex.userdata
    tz, tz_src = common["tz"], common["tz_src"]
    known_tz = bool((tz != tzm.TZ_NONE).any())
    for name, sel in selections.items():
        if not force and not _keep(ex, sel, name, rows):
            continue
        rendered = {}
        for k in MINUTE_TRACKS:
            r = ex.records[k]
            m = sel[r["src"]] if len(r["src"]) else np.zeros(0, bool)
            x = grid.render(k, r["t0"][m], r["t1"][m], r["value"][m], r["src"][m], idate)
            rendered[k] = grid.to_uint(x, "uint8" if k == "sleep" else dtype)
        for k in DAILY_TRACKS:
            r = ex.records[k]
            m = sel[r["src"]] if len(r["src"]) else np.zeros(0, bool)
            rendered[k] = grid.to_uint(grid.daily(r["t0"][m], r["value"][m], idate), dtype)
        data = {"idate": common["idate"]}
        for k in ("steps", "sleep", "bpm", "rhr", "hrv", "weight"):
            if (rendered[k] > 0).any():
                data[k] = rendered[k]
        workout = _workout_array(rows, name, idate)
        if workout is not None:
            data["workout"] = workout
        if common.get("location") is not None:
            data["location"] = common["location"]
        if known_tz:
            data["tz"] = tz
            data["tz_src"] = tz_src
        fields = {
            "platform": PLATFORM_LABEL.get(ex.platform, ex.platform),
            "device": name,
            "dob": u.get("dob") or "",
            "sex": u.get("sex") or "",
            "height_cm": u.get("height_cm"),
        }
        for k in MINUTE_TRACKS:
            if k in data:
                fields[k + "_clock"] = ex.clocks.get(k, "UTC")
        data["metadata"] = metadata_json(fields)
        if force or any(k in data for k in ("steps", "sleep", "bpm", "rhr", "hrv", "weight", "workout")):
            yield name, data


def save_npz(path, data):
    """
    Write ``data`` to a compressed ``.npz``. ``idate`` is the first array in the
    archive; every other key stays in its current order. Values are unchanged.

    Parameters
    ----------
    path : str
        Destination path.
    data : dict
        Array name to array. ``idate`` is written first.

    Returns
    -------
    None
    """
    items = [(k, v) for k, v in data.items() if k != "idate"]
    if "idate" in data:
        items.insert(0, ("idate", data["idate"]))
    np.savez_compressed(path, **dict(items))


def write(ex, path, out_dir, user=None, localize=False, tz_file=None, t_parse=None, dtype="uint8"):
    """
    Write one ``.npz`` per group and device into ``out_dir``. Nothing else is written.


    Parameters
    ----------
    ex
        Parsed export.
    path : str
        Export that was read. Used only in the summary.
    out_dir : str
        Folder for the npz files.
    user : str, optional
        Name recorded in the summary.
    localize : bool, default False
        Put every track on local time after the arrays are built.
    tz_file : str, optional
        ``motionscope_locations_v1`` file.
    t_parse : float, optional
        Seconds already spent reading the export.
    dtype : {"uint8", "uint16"}, default "uint8"
        Type of steps, bpm, rhr, hrv and weight; values are clipped to its range.
        sleep is always uint8.

    Returns
    -------
    dict
        A summary of the run (not written to disk).
    """
    import mhealthdata
    tstart = time.time() - (t_parse or 0)
    out_dir = os.path.expanduser(str(out_dir))
    if user is None:
        p = str(path).rstrip("/")
        user = os.path.basename(os.path.dirname(p) if os.path.isfile(p) else p)

    arrays, info = build_arrays(ex, tz_file, dtype=dtype)
    info.pop("_tz")
    info.pop("devices")
    os.makedirs(out_dir, exist_ok=True)
    files = []
    tz_after = None
    for name, data in arrays:
        # build_arrays has already run tz_fix. -l only shifts UTC tracks by that tz.
        if localize:
            data = tzm.localize(data, tz_file=tz_file)
            if name == GROUPS[0]:
                tz_after = {k: int((data["tz_src"] == v).sum()) for k, v in tzm.TZ_SRC.items()}
        fname = name + ".npz"
        save_npz(os.path.join(out_dir, fname), data)
        files.append(fname)
        del data

    run = {
        "mhealthdata": mhealthdata.__version__,
        "platform": ex.platform,
        "input": os.path.abspath(os.path.expanduser(str(path))),
        "user": user,
        "localized": bool(localize),
        "dtype": grid.uint_dtype(dtype).name,
        "tz_file": tz_file,
        "clocks": dict(ex.clocks),
        "records": {k: int(len(v["t0"])) for k, v in ex.records.items()},
    }
    run.update(ex.run_info)
    run.update({
        "seconds_parse": round(t_parse, 1) if t_parse is not None else None,
        "seconds_total": round(time.time() - tstart, 1),
        "peak_rss_mb_process": peak_rss_mb(),
        "files": files,
    })
    run.update(info)
    if localize:
        run["tz_days_by_source_after_localize"] = tz_after
    return run


def peak_rss_mb():
    """Peak resident memory of this process so far (MB).

    Returns
    -------
    float or None
        Megabytes, or None where the resident-set size is unavailable.
    """
    import sys
    try:
        import resource
    except ImportError:         # Windows
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 2 ** 20 if sys.platform == "darwin" else r / 2 ** 10)
