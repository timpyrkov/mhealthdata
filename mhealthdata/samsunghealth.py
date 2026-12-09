# -*- coding: utf-8 -*-
"""
Samsung Health export reader (zip or extracted folder).

Clocks:

- **bpm**, **sleep**: CSV ``start_time``/``end_time`` are UTC; every row carries its own
  ``time_offset`` (``UTC+0300``), which is used as tz evidence (``record``).
- **steps**: per-device day files (``pedometer_day_summary``, else ``step_daily_trend``) hold
  144 ten-minute bins of the **local** day; they are kept on the local clock. Bins that carry an
  ``mStartTime`` (an exact UTC instant) also give that day's offset.

The "Combined"/"all_target" pseudo-devices (device group 0) merge the real devices and are
skipped to avoid double counting.
"""

import io
import os
import re
import json
import zipfile
import datetime as dt
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from mhealthdata.parsers import Archive as _Archive
from mhealthdata.export import Export, SourceIndex
from mhealthdata.applehealth import _safe_name

DEVICE_GROUPS = {360001: "mobile", 360003: "wearable"}
SLEEP_STAGES = {40001: 1, 40002: 5, 40003: 7, 40004: 3}   # awake, light, deep, rem
SLEEP_SESSION = 6                                         # asleep, sessions without stages
EXERCISE_TYPES = {0: "Other", 1001: "Walking", 1002: "Running", 11007: "Cycling", 13001: "Hiking",
                  14001: "Swimming"}
TZ_CSVS = ("tracker.heart_rate", "sleep", "sleep_stage", "weight", "stress", "tracker.oxygen_saturation",
           "exercise", "height", "floors_climbed", "blood_pressure")


class Archive(_Archive):
    """Samsung Health export: the shared zip reader plus the shealth CSV tables.

    Parameters
    ----------
    path : str
        Zip path or directory. See :class:`mhealthdata.parsers.Archive`.
    """

    def csv_name(self, category):
        """Path of the csv for one Samsung category.

        Parameters
        ----------
        category : str
            Table name, such as ``tracker.heart_rate``.

        Returns
        -------
        str or None
            The shortest matching member, or None when the table is absent.
        """
        rx = re.compile(r"^com\.samsung\.(?:shealth|health)\." + re.escape(category) + r"\.\d+\.csv$")
        m = [n for n in self.names if rx.match(n.rsplit("/", 1)[-1]) and "/jsons/" not in "/" + n]
        return min(m, key=len) if m else None

    def csv(self, category):
        """CSV as a DataFrame (first line is a title), column prefixes stripped; None if absent.

        Parameters
        ----------
        category : str
            Table name, such as ``tracker.heart_rate``.

        Returns
        -------
        pandas.DataFrame or None
            None when the table is absent.
        """
        name = self.csv_name(category)
        if name is None:
            return None
        df = pd.read_csv(io.BytesIO(self.read(name)), skiprows=1, index_col=False, low_memory=False)
        df.columns = [c.rsplit(".", 1)[-1] if c.startswith("com.samsung") else c for c in df.columns]
        df = df.loc[:, ~df.columns.duplicated()]
        return df

    def json(self, basename):
        """One json member, parsed.

        Parameters
        ----------
        basename : str
            File name, without directories.

        Returns
        -------
        dict or list or None
            None when the member is absent or not json.
        """
        name = self.base.get(basename)
        if name is None:
            return None
        try:
            return json.loads(self.read(name))
        except (ValueError, KeyError):
            return None


def is_samsunghealth_export(path):
    """True when the path holds a Samsung Health export.

    Parameters
    ----------
    path : str
        Zip or folder.

    Returns
    -------
    bool
    """
    try:
        a = Archive(path)
    except (zipfile.BadZipFile, FileNotFoundError, IsADirectoryError, NotADirectoryError):
        return False
    try:
        return a.csv_name("device_profile") is not None or a.csv_name("tracker.heart_rate") is not None
    finally:
        a.close()


def _utc_seconds(s):
    """'2021-08-13 17:40:29.360' (UTC) -> int64 seconds; NaT or a 1970-01-01 null -> -1."""
    t = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
    t = t.astype("datetime64[s]").astype(np.int64)
    # Samsung writes an empty time as 1970-01-01. Anything before 2000 is not a real record.
    return np.where(t < 946684800, -1, t)


def _day_seconds(value):
    """
    Local midnight as Samsung stores it: epoch milliseconds, or ``YYYY-MM-DD HH:MM:SS.fff``.

    Both mean the same instant. Newer exports write the text form.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value != value:
            return -1
        return int(value) // 1000
    s = str(value).strip()
    if s.lstrip("-").isdigit():
        return int(s) // 1000
    sec = int(_utc_seconds([s])[0])
    return sec if sec >= 0 else -1


def _offset_minutes(s):
    """'UTC+0300' -> 180; invalid -> NaN."""
    s = pd.Series(s, dtype="string").str.extract(r"UTC([+-])(\d\d)(\d\d)")
    sign = np.where(s[0] == "-", -1, 1)
    return (sign * (pd.to_numeric(s[1]) * 60 + pd.to_numeric(s[2]))).to_numpy(np.float64)


class _Sources(SourceIndex):
    """deviceuuid -> source index; classes from device_profile."""

    def __init__(self, profile):
        """Index devices from the device-profile table."""
        super().__init__()
        self.profile = {}
        if profile is not None:
            for _, r in profile.iterrows():
                self.profile[str(r.get("deviceuuid"))] = r

    def get(self, uuid, pkg=None):
        """Source index for this device uuid, creating the entry on first use."""
        return super().get(str(uuid), pkg)

    def _new(self, uuid, pkg):
        """Source entry from device_profile, or a mobapp named after the package."""
        r = self.profile.get(uuid)
        if r is not None:
            group = int(r["device_group"]) if pd.notna(r.get("device_group")) else -1
            name, model = r.get("name"), r.get("model")
            name = None if pd.isna(name) else str(name)
            model = None if pd.isna(model) else str(model)
            cls = DEVICE_GROUPS.get(group, "skip" if group == 0 else "mobapp")
            label = model if cls == "mobile" or not name or name == "My Device" else name
            dev = _safe_name(label or uuid)
            s = {"source": label or uuid, "device": name or "", "manufacturer": str(r.get("manufacturer") or ""),
                 "model": model or "", "uuid": uuid, "cls": cls, "dev": dev, "rule": f"device_group {group}"}
        else:
            app = str(pkg).rsplit(".", 1)[-1] if pkg and not pd.isna(pkg) else "unknown"
            s = {"source": app, "device": "", "manufacturer": "", "model": "", "uuid": uuid,
                 "cls": "mobapp", "dev": _safe_name(app), "rule": "not in device_profile"}
        return s

    def ids(self, uuids, pkgs=None, track=None):
        """Source index of each uuid, and add ``track`` to those sources' counts."""
        pk = pkgs if pkgs is not None else [None] * len(uuids)
        out = np.array([self.get(u, p) for u, p in zip(uuids, pk)], dtype=np.int32)
        if track:
            for i, c in zip(*np.unique(out, return_counts=True)):
                self.list[i]["n"][track] += int(c)
        return out


def _empty():
    """Empty ``t0``, ``t1``, ``value``, and ``src`` columns."""
    return dict(t0=np.zeros(0, np.int64), t1=np.zeros(0, np.int64),
                value=np.zeros(0, np.float32), src=np.zeros(0, np.int32))


def _cols(t0, t1, value, src):
    """Keep the rows whose times and value are finite."""
    ok = (t0 >= 0) & (t1 >= 0) & np.isfinite(value)
    return dict(t0=np.asarray(t0)[ok].astype(np.int64), t1=np.asarray(t1)[ok].astype(np.int64),
                value=np.asarray(value)[ok].astype(np.float32), src=np.asarray(src)[ok].astype(np.int32))


def parse_export(path):
    """
    Read a Samsung Health export into the platform-neutral structure of :mod:`mhealthdata.export`.


    Parameters
    ----------
    path : str
        Samsung Health zip or folder.

    Returns
    -------
    mhealthdata.export.Export
        Records, sources, clocks, and time-zone evidence.
    """
    a = Archive(path)
    ex = Export("samsunghealth", {"steps": "Local", "sleep": "UTC", "bpm": "UTC"})
    try:
        _parse(a, ex)
    finally:
        a.close()
    return ex


def _parse(a, ex):
    """Fill one export from the Samsung csv tables."""
    profile = a.csv("device_profile")
    srcs = _Sources(profile)
    tz_votes = defaultdict(Counter)

    def vote(df):
        """Count each row's time offset on the day it starts."""
        if df is None or "time_offset" not in df or "start_time" not in df:
            return
        t = _utc_seconds(df["start_time"])
        off = _offset_minutes(df["time_offset"])
        ok = (t >= 0) & np.isfinite(off)
        days = t[ok] // 86400 + 719163
        for d, o in zip(days.tolist(), off[ok].astype(int).tolist()):
            tz_votes[d][o] += 1

    # heart rate
    hr = a.csv("tracker.heart_rate")
    if hr is not None and "heart_rate" in hr:
        t0, t1 = _utc_seconds(hr["start_time"]), _utc_seconds(hr["end_time"])
        t1 = np.where(t1 < t0, t0, t1)
        src = srcs.ids(hr["deviceuuid"], hr.get("pkg_name"), "bpm")
        ex.records["bpm"] = _cols(t0, t1, pd.to_numeric(hr["heart_rate"], errors="coerce").to_numpy(), src)
        vote(hr)
    else:
        ex.records["bpm"] = _empty()

    # sleep: stages, plus sessions that have no stages.
    # A stage belongs to its session (sleep_id == datauuid). Samsung tags the session with the
    # wristband and, on the Galaxy Fit3, tags every stage of that same night with the phone.
    parts = []
    sl = a.csv("sleep")
    session_device = {}
    if sl is not None and "datauuid" in sl.columns and "deviceuuid" in sl.columns:
        session_device = dict(zip(sl["datauuid"].astype(str), sl["deviceuuid"].astype(str)))
    st = a.csv("sleep_stage")
    staged = set()
    if st is not None:
        code = pd.to_numeric(st["stage"], errors="coerce").map(SLEEP_STAGES).to_numpy(np.float64)
        uuid = st["deviceuuid"]
        if session_device and "sleep_id" in st.columns:
            parent = st["sleep_id"].astype(str).map(session_device)
            uuid = uuid.where(parent.isna(), parent)
        src = srcs.ids(uuid, st.get("pkg_name"), "sleep")
        parts.append(_cols(_utc_seconds(st["start_time"]), _utc_seconds(st["end_time"]), code, src))
        staged = set(st["sleep_id"].astype(str))
        vote(st)
    if sl is not None:
        sl = sl[~sl["datauuid"].astype(str).isin(staged)]
        src = srcs.ids(sl["deviceuuid"], sl.get("pkg_name"), "sleep")
        parts.append(_cols(_utc_seconds(sl["start_time"]), _utc_seconds(sl["end_time"]),
                           np.full(len(sl), SLEEP_SESSION, np.float64), src))
        vote(sl)
    ex.records["sleep"] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else _empty()

    # steps: local 10-minute bins
    ex.records["steps"], bin_offsets = _steps(a, srcs, ex)
    for d, o in bin_offsets.items():
        tz_votes[d][o] += 1

    # weight
    w = a.csv("weight")
    if w is not None and "weight" in w:
        t = _utc_seconds(w["start_time"])
        src = srcs.ids(w["deviceuuid"], w.get("pkg_name"), "weight")
        ex.records["weight"] = _cols(t, t, pd.to_numeric(w["weight"], errors="coerce").to_numpy(), src)
        vote(w)
    else:
        ex.records["weight"] = _empty()
    ex.records["rhr"] = _empty()
    ex.records["hrv"] = _empty()
    ex.records["height"] = _empty()

    for cat in TZ_CSVS:
        if cat not in ("tracker.heart_rate", "sleep", "sleep_stage", "weight"):
            vote(a.csv(cat))

    ex.tz_evidence = [("record", {d: c.most_common(1)[0][0] for d, c in tz_votes.items()})]
    ex.sources = srcs.list
    for s in ex.sources:
        s["n"] = dict(s["n"])
    _userdata(a, ex)
    ex.workouts = _workouts(a, srcs)
    ex.sources = srcs.list
    ex.run_info.update(workouts=len(ex.workouts),
                       workout_routes=sum(1 for w in ex.workouts if w.get("_route")))


def _steps(a, srcs, ex):
    """
    Per-device 10-minute step bins on the local clock, and day offsets from ``mStartTime``.

    ``pedometer_day_summary`` is used first (it keeps the real device of older phones). Days for
    which none of its day files exist are taken from ``step_daily_trend``.
    """
    offsets = {}
    t0, val, src = [], [], []
    days_done = set()
    used = Counter()
    missing = Counter()
    for cat, col in (("tracker.pedometer_day_summary", "mStepCount"), ("step_daily_trend", "count")):
        df = a.csv(cat)
        if df is None or "binning_data" not in df:
            continue
        new_days = set()
        for uuid, pkg, binning, day_time in zip(df["deviceuuid"], df.get("pkg_name", [None] * len(df)),
                                                 df["binning_data"], df["day_time"]):
            s = srcs.get(uuid, pkg)
            if srcs.list[s]["cls"] == "skip" or not isinstance(binning, str):
                continue
            day0 = _day_seconds(day_time)        # local midnight, written as UTC midnight
            if day0 < 0:
                continue
            day = day0 // 86400 + 719163
            if day in days_done:
                continue
            bins = a.json(binning)
            if not bins:
                missing[cat] += 1
                continue
            v = np.array([b.get(col, 0) or 0 for b in bins], np.float64)
            k = np.flatnonzero(v > 0)
            t0.append(day0 + 600 * k)
            val.append(v[k])
            src.append(np.full(len(k), s, np.int32))
            srcs.list[s]["n"]["steps"] += len(k)
            new_days.add(day)
            used[cat] += 1
            st = bins[0].get("mStartTime")
            if st:
                offsets.setdefault(day, int(round((day0 * 1000 - int(st)) / 60000)))
        days_done |= new_days
    if missing:
        ex.warnings.append(f"step day files referenced but missing in the export: {dict(missing)}")
    ex.run_info["step_device_days_from"] = dict(used)
    if not t0:
        return _empty(), offsets
    t0 = np.concatenate(t0)
    return dict(t0=t0, t1=t0 + 600, value=np.concatenate(val).astype(np.float32),
                src=np.concatenate(src)), offsets


def _userdata(a, ex):
    """Birth date, sex, and height from the user profile."""
    u = ex.userdata
    up = a.csv("user_profile")
    if up is not None:
        val = up["text_value"].astype(object).where(up["text_value"].notna(), up.get("float_value"))
        d = dict(zip(up["key"].astype(str), val))
        b = str(d.get("birth_date") or "")
        u["dob"] = f"{b[:4]}-{b[4:6]}-{b[6:8]}" if re.fullmatch(r"\d{8}", b) else (b or None)
        g = str(d.get("gender") or "").upper()
        u["sex"] = {"M": "male", "F": "female"}.get(g, g.lower() or None)
        h = pd.to_numeric(pd.Series([d.get("height")]), errors="coerce")[0]
        u["height_cm"] = float(h) if pd.notna(h) else None
    hc = a.csv("height")
    if hc is not None and len(hc):
        hc = hc.sort_values("start_time")
        u["height_cm"] = float(hc["height"].iloc[-1])
    w = ex.records["weight"]
    if len(w["t0"]):
        i = int(np.argmax(w["t0"]))
        u["weight_kg"] = round(float(w["value"][i]), 1)
    name = a.csv_name("device_profile") or ""
    m = re.search(r"\.(\d{14})\.csv$", name)
    if m:
        u["export_date"] = dt.datetime.strptime(m.group(1), "%Y%m%d%H%M%S").isoformat(sep=" ")
    u["export_file"] = os.path.abspath(a.path)


def _workouts(a, srcs):
    """Workout dicts from the exercise table."""
    from mhealthdata import parsers
    e = a.csv("exercise")
    out = []
    if e is None or "start_time" not in e:
        return out
    t0, t1 = _utc_seconds(e["start_time"]), _utc_seconds(e["end_time"])
    off = _offset_minutes(e["time_offset"]) if "time_offset" in e else np.full(len(e), np.nan)
    for i, (_, r) in enumerate(e.iterrows()):
        if t0[i] < 0:
            continue
        s = srcs.list[srcs.get(r.get("deviceuuid"), r.get("pkg_name"))]
        w = {"t0": int(t0[i]), "t1": int(max(t1[i], t0[i])), "offset": None if np.isnan(off[i]) else int(off[i]),
             "type": EXERCISE_TYPES.get(int(r["exercise_type"]) if pd.notna(r.get("exercise_type")) else 0,
                                        f"code_{r.get('exercise_type')}"),
             "duration_min": r.get("duration") / 60000 if pd.notna(r.get("duration")) else None,
             "distance_m": r.get("distance"), "calories_kcal": r.get("calorie"),
             "altitude_gain_m": r.get("altitude_gain"), "avg_hr": r.get("mean_heart_rate"),
             "max_hr": r.get("max_heart_rate"), "source": s["source"], "device": s.get("dev") or "",
             "device_class": s["cls"]}
        loc = r.get("location_data")
        pts = a.json(loc) if isinstance(loc, str) else None
        if pts:
            lat = [p["latitude"] for p in pts if "latitude" in p]
            lon = [p["longitude"] for p in pts if "longitude" in p]
            if lat:
                route = {"lat": float(np.median(lat)), "lon": float(np.median(lon))}
                route["tz"] = parsers.gps_zone(route["lat"], route["lon"])
                w["_route"] = route
        out.append(w)
    routes = [w["_route"] for w in out if w.get("_route")]
    for r, (cc, city) in zip(routes, parsers.gps_places([(r["lat"], r["lon"]) for r in routes])):
        r["country"], r["city"] = cc, city
    return out


def _f(v, nd):
    """Rounded float as text, or an empty string when the value is missing."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ""
    return "" if np.isnan(v) else round(v, nd)


def prepare(ex):
    """GPS evidence, workout rows and per-day places for :func:`mhealthdata.export.write`.

    Parameters
    ----------
    ex
        Parsed Samsung export. Route evidence, ``workout_rows``, and ``day_places`` are set on it.

    Returns
    -------
    None
    """
    from mhealthdata import tz as tzm, parsers
    gps_days = {}
    for w in ex.workouts:
        r = w.get("_route")
        if r and r.get("tz"):
            day = w["t0"] // 86400 + 719163
            gps_days.setdefault(day, tzm.zone_offset(r["tz"], day))
    ex.tz_evidence.append(("gps", gps_days))
    names = {v: k for k, v in tzm.TZ_SRC.items()}
    fmt = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    def workout_rows(idate, tz, tz_src):
        """Workout rows for the export writer."""
        rows = []
        for w in ex.workouts:
            r = w.get("_route") or {}
            off, how = w["offset"], "record"
            if off is None:
                i = w["t0"] // 86400 + 719163 - int(idate[0])
                off, how = (int(tz[i]), names[int(tz_src[i])]) if 0 <= i < len(tz) and tz[i] != tzm.TZ_NONE else (None, "")
            rows.append({
                "start_utc": fmt(w["t0"]), "end_utc": fmt(w["t1"]),
                "start_local": fmt(w["t0"] + off * 60) if off is not None else "",
                "end_local": fmt(w["t1"] + off * 60) if off is not None else "",
                "tz_offset_min": off if off is not None else "", "tz_src": how, "tz_name": r.get("tz") or "",
                "type": w["type"], "duration_min": _f(w["duration_min"], 2), "distance_m": _f(w["distance_m"], 1),
                "calories_kcal": _f(w["calories_kcal"], 1), "altitude_gain_m": _f(w["altitude_gain_m"], 1),
                "avg_hr": _f(w["avg_hr"], 1), "max_hr": _f(w["max_hr"], 1),
                "source": w["source"], "device": w.get("device") or "", "device_class": w["device_class"],
                "has_route": "yes" if r else "no", "country": r.get("country") or "", "city": r.get("city") or "",
            })
        rows.sort(key=lambda x: x["start_utc"])
        return rows

    def day_places(idate, tz, tz_src, tz_file):
        """Zone name for each day, from routes and stamped offsets."""
        i0, n = int(idate[0]), len(idate)
        out = {}
        for w in ex.workouts:
            r = w.get("_route")
            if r and r.get("tz"):                   # no zone without the [geo] extra
                i = w["t0"] // 86400 + 719163 - i0
                if 0 <= i < n:
                    zc, zcity = parsers.zone_place(r.get("tz"))
                    out[i] = (r.get("tz"), r.get("country") or zc, r.get("city") or zcity, "gps")
        if tz_file is not None:
            for day, e in tzm.tz_file_days(tz_file, idate).items():
                zc, zcity = parsers.zone_place(e["tz"])
                out[day - i0] = (e["tz"], e.get("country") or zc, e.get("city") or zcity, "file")
        return out

    ex.workout_rows = workout_rows
    ex.day_places = day_places


def process(path, out_dir, user=None, localize=False, tz_file=None, dtype="uint8", **kw):
    """Samsung Health export -> ``out_dir`` (same files as Apple Health).

    Parameters
    ----------
    path : str
        Samsung Health zip or folder.
    out_dir : str
        Folder for the npz files.
    user : str, optional
        Name recorded in the summary.
    localize : bool, default False
        Put every track on local time.
    tz_file : str, optional
        ``motionscope_locations_v1`` file.
    dtype : {"uint8", "uint16"}, default "uint8"
        Type of steps, bpm, rhr, hrv and weight; values are clipped to its range. sleep is always uint8.

    Returns
    -------
    dict
        The run summary from :func:`mhealthdata.export.write`.
    """
    from mhealthdata.parsers import SamsungHealthLoader
    return SamsungHealthLoader(path).save(out_dir, user=user, localize=localize, tz_file=tz_file, dtype=dtype)
