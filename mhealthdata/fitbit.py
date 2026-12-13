# -*- coding: utf-8 -*-
"""
Fitbit export reader (``MyFitbitData`` zip or extracted folder).

Clocks:

- **steps**, **bpm** (``steps-*.json``, ``heart_rate-*.json``): ``dateTime`` is UTC.
- **sleep** (``sleep-*.json``): local times without an offset; kept on the local clock.

Time zone per night (``tz_src = aligned``): the shift that puts the night's sleep (local
clock) over the quiet, low-heart-rate period of the same tracker's UTC data. Nights where
no shift clearly wins stay unknown (``tz = -1``).

All records come from one tracker: device class ``wearable``, device file ``Fitbit``.
"""

import re
import json
import datetime as dt
from collections import Counter

import numpy as np

from mhealthdata.parsers import Archive
from mhealthdata.export import Export

SLEEP_LEVELS = {"wake": 1, "awake": 1, "restless": 4, "asleep": 6, "light": 5, "deep": 7, "rem": 3, "unknown": 2}
EPOCH_ORD = 719163

_RX_HR = re.compile(rb'"dateTime"\s*:\s*"(\d\d)/(\d\d)/(\d\d) (\d\d):(\d\d):(\d\d)"\s*,\s*'
                    rb'"value"\s*:\s*\{\s*"bpm"\s*:\s*(\d+)')
_RX_STEPS = re.compile(rb'"dateTime"\s*:\s*"(\d\d)/(\d\d)/(\d\d) (\d\d):(\d\d):(\d\d)"\s*,\s*'
                       rb'"value"\s*:\s*"(\d+)"')


def _files(a, folder, prefix, ext=".json"):
    """Archive members in one folder whose file name starts with ``prefix``."""
    out = []
    for n in a.names:
        if "__MACOSX" in n:
            continue
        parts = n.split("/")
        if len(parts) >= 2 and parts[-2] == folder and parts[-1].startswith(prefix) and parts[-1].endswith(ext):
            out.append(n)
    return sorted(out)


def is_fitbit_export(path):
    """True when the path holds a Fitbit export.

    Parameters
    ----------
    path : str
        Zip or folder.

    Returns
    -------
    bool
        True when a steps or heart-rate file is present.
    """
    try:
        a = Archive(path)
    except Exception:
        return False
    try:
        return bool(_files(a, "Physical Activity", "steps-") or _files(a, "Physical Activity", "heart_rate-"))
    finally:
        a.close()


def _mdy_seconds(m):
    """regex groups (MM, DD, YY, hh, mm, ss, value) -> (seconds, values)"""
    if not m:
        return np.zeros(0, np.int64), np.zeros(0, np.float64)
    arr = np.array(m, dtype="S4").astype(np.int64)
    mo, d, y, hh, mi, ss, v = arr.T
    return _days_from_civil(2000 + y, mo, d) * 86400 + hh * 3600 + mi * 60 + ss, v.astype(np.float64)


def _days_from_civil(y, m, d):
    """Vectorised days since 1970-01-01 (H. Hinnant's algorithm)."""
    y = y - (m <= 2)
    era = np.floor_divide(y, 400)
    yoe = y - era * 400
    doy = (153 * (m + np.where(m > 2, -3, 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def _local_seconds(s):
    """'2016-02-08T03:57:30.000' -> seconds on the local clock."""
    return int(np.datetime64(s[:19], "s").astype(np.int64))


def parse_export(path):
    """Read a Fitbit export into the platform-neutral structure.

    Parameters
    ----------
    path : str
        ``MyFitbitData`` zip or its folder.

    Returns
    -------
    mhealthdata.export.Export
        Records, sources, clocks, and time-zone evidence.
    """
    a = Archive(path)
    ex = Export("fitbit", {"steps": "UTC", "sleep": "Local", "bpm": "UTC"})
    try:
        _parse(a, ex)
    finally:
        a.close()
    return ex


def _empty():
    """Empty ``t0``, ``t1``, ``value``, and ``src`` columns."""
    return dict(t0=np.zeros(0, np.int64), t1=np.zeros(0, np.int64),
                value=np.zeros(0, np.float32), src=np.zeros(0, np.int32))


def _parse(a, ex):
    """Fill one export from the Fitbit json and csv files."""
    ex.sources = [{"source": "Fitbit", "device": "", "manufacturer": "Fitbit", "model": "", "cls": "wearable",
                   "dev": "Fitbit", "rule": "fitbit", "n": {}}]
    n = ex.sources[0]["n"]

    # heart rate, UTC, a sample every few seconds
    ts, vs = [], []
    n_samples = 0
    for f in _files(a, "Physical Activity", "heart_rate-"):
        t, v = _mdy_seconds(_RX_HR.findall(a.read(f)))
        ok = v > 0
        n_samples += int(ok.sum())
        minute, inv = np.unique(t[ok] // 60, return_inverse=True)     # mean per minute
        ts.append(minute * 60)
        vs.append(np.bincount(inv, weights=v[ok]) / np.bincount(inv))
    t = np.concatenate(ts) if ts else np.zeros(0, np.int64)
    v = np.concatenate(vs) if vs else np.zeros(0)
    ex.records["bpm"] = dict(t0=t, t1=t, value=v.astype(np.float32), src=np.zeros(len(t), np.int32))
    n["bpm"] = n_samples
    ex.run_info["bpm_samples"] = n_samples

    # steps, UTC, one value per minute (zeros included)
    ts, vs = [], []
    for f in _files(a, "Physical Activity", "steps-"):
        t, v = _mdy_seconds(_RX_STEPS.findall(a.read(f)))
        ts.append(t)
        vs.append(v)
    t = np.concatenate(ts) if ts else np.zeros(0, np.int64)
    v = np.concatenate(vs) if vs else np.zeros(0)
    ok = v > 0
    ex.records["steps"] = dict(t0=t[ok], t1=t[ok] + 60, value=v[ok].astype(np.float32),
                               src=np.zeros(ok.sum(), np.int32))
    n["steps"] = int(ok.sum())

    # sleep, local clock
    logs = []
    for f in _files(a, "Sleep", "sleep-"):
        try:
            logs += json.loads(a.read(f))
        except ValueError:
            ex.warnings.append(f"unreadable {f.rsplit('/', 1)[-1]}")
    ex.records["sleep"], nights = _sleep(logs)
    n["sleep"] = len(ex.records["sleep"]["t0"])

    # daily values
    ex.records["rhr"] = _rhr(a)
    ex.records["weight"] = _weight(a, ex)
    ex.records["hrv"] = _empty()
    ex.records["height"] = _empty()
    n["rhr"], n["weight"] = len(ex.records["rhr"]["t0"]), len(ex.records["weight"]["t0"])

    _profile(a, ex)
    aligned, stats = align_nights(nights, ex.records["steps"], ex.records["bpm"])
    ex.tz_evidence = [("aligned", aligned)]
    ex.run_info["sleep_nights"] = stats
    ex.workouts = _exercises(a)
    ex.run_info["workouts"] = len(ex.workouts)


def _sleep(logs):
    """Sleep logs -> local-clock records, and main nights as (start, end, local date ordinal)."""
    t0, t1, code, nights = [], [], [], []
    seen = set()
    for log in logs:
        if log.get("logId") in seen or not log.get("startTime"):
            continue
        seen.add(log.get("logId"))
        s = _local_seconds(log["startTime"]) // 60
        e = -(-_local_seconds(log["endTime"]) // 60)
        if e <= s or e - s > 1440:
            continue
        m = np.zeros(e - s, np.uint8)
        lv = log.get("levels") or {}
        for key in ("data", "shortData"):        # short wakes overwrite the long stages
            for seg in lv.get(key) or []:
                c = SLEEP_LEVELS.get(seg.get("level"))
                if c is None:
                    continue
                a = _local_seconds(seg["dateTime"]) // 60 - s
                b = a + max(1, int(round(seg.get("seconds", 0) / 60)))
                m[max(a, 0):max(min(b, len(m)), 0)] = c
        if not m.any():
            m[:] = SLEEP_LEVELS["asleep"]
        # back to runs
        edges = np.flatnonzero(np.diff(np.r_[-1, m.astype(np.int16), -1]))
        for i, j in zip(edges[:-1], edges[1:]):
            if m[i]:
                t0.append((s + i) * 60)
                t1.append((s + j) * 60)
                code.append(m[i])
        if log.get("mainSleep", True) and e - s >= 180:
            nights.append((s, e, dt.date.fromisoformat(log.get("dateOfSleep") or log["endTime"][:10]).toordinal()))
    rec = dict(t0=np.array(t0, np.int64), t1=np.array(t1, np.int64), value=np.array(code, np.float32),
               src=np.zeros(len(t0), np.int32))
    return rec, nights


def align_nights(nights, steps, bpm, step=60, lo=-720, hi=840, window=3, margin=0.1, min_score=0.3):
    """
    Per-night UTC offset from local sleep vs UTC steps and heart rate.

    For every shift ``o`` (minutes, on a ``step`` grid; whole hours by default because a 30-min
    grid mostly picks up sleep-onset noise; pass ``step=30`` for India/Iran-type zones), a night's local window maps to UTC
    ``[start - o, end - o)``. Score = (share of minutes with steps in the 2 h around the window −
    share inside) + (mean HR around − mean HR inside) / 10 bpm. Single nights are noisy (people
    lie awake, sleep detection is fuzzy), so each night uses the mean score curve of the nights
    within ``window`` days around it. The best shift is kept when it beats every shift at least
    1 h away by ``margin`` and scores at least ``min_score``. A night that repeats the night
    before or after to the minute (same start time and length) is a manual or default entry and
    is left out.


    Parameters
    ----------
    nights : sequence
        ``(start minute, end minute, day ordinal)`` for each night.
    steps, bpm : ndarray
        UTC minute grids, shape (N, 1440).
    step : int, default 60
        Shift grid, in minutes.
    lo, hi : int, default -720 and 840
        Shift range, in minutes, local minus UTC.
    window : int, default 3
        Nights within this many days share one score curve.
    margin : float, default 0.1
        How far a rival shift must fall below the best score.
    min_score : float, default 0.3
        Lowest score that still counts as an alignment.

    Returns
    -------
    (dict, dict)
        {local date ordinal: offset}, and counts of aligned / ambiguous / no-data / repeated nights.
    """
    stats = Counter()
    nights = sorted(nights, key=lambda x: x[2])
    shape = [((s % 1440), e - s, day) for s, e, day in nights]
    repeated = [any(j != i and abs(shape[j][2] - shape[i][2]) == 1 and shape[j][:2] == shape[i][:2]
                    for j in (i - 1, i + 1) if 0 <= j < len(shape)) for i in range(len(shape))]
    if any(repeated):
        stats["repeated"] = int(sum(repeated))
        nights = [n for n, r in zip(nights, repeated) if not r]
    if not nights or len(bpm["t0"]) == 0:
        stats["no_data"] = len(nights)
        return {}, dict(stats)
    m0 = int(min(bpm["t0"].min(), steps["t0"].min() if len(steps["t0"]) else bpm["t0"].min())) // 60 - 2000
    m1 = int(max(bpm["t0"].max(), steps["t0"].max() if len(steps["t0"]) else 0)) // 60 + 2000
    size = m1 - m0
    hr_sum = np.bincount(bpm["t0"] // 60 - m0, weights=bpm["value"], minlength=size)
    hr_n = np.bincount(bpm["t0"] // 60 - m0, minlength=size)
    act = np.zeros(size, bool)
    if len(steps["t0"]):
        act[steps["t0"] // 60 - m0] = True
    c_hr_s, c_hr_n, c_act = (np.r_[0, np.cumsum(x)] for x in (hr_sum, hr_n, act))

    def seg(a, b):
        """minutes, active minutes, mean HR, minutes with HR"""
        a, b = max(a - m0, 0), min(b - m0, size)
        if b <= a:
            return 0, 0, np.nan, 0
        k = c_hr_n[b] - c_hr_n[a]
        return b - a, c_act[b] - c_act[a], (c_hr_s[b] - c_hr_s[a]) / k if k else np.nan, k

    shifts = np.arange(lo, hi + 1, step)
    nights = sorted(nights, key=lambda x: x[2])
    curves = np.full((len(nights), len(shifts)), np.nan)
    for i, (s, e, day) in enumerate(nights):
        for j, o in enumerate(shifts):
            a, b = s - o, e - o
            n_in, a_in, h_in, k_in = seg(a, b)
            if n_in == 0 or k_in < 0.3 * (b - a):          # tracker not worn enough
                continue
            nb, ab, hb, _ = seg(a - 120, a)
            na, aa, ha, _ = seg(b, b + 120)
            if nb + na == 0 or (np.isnan(hb) and np.isnan(ha)):
                continue
            curves[i, j] = ((ab + aa) / (nb + na) - a_in / n_in) + (np.nanmean([hb, ha]) - h_in) / 10
    days = np.array([n[2] for n in nights])
    out = {}
    for i, day in enumerate(days):
        if np.isnan(curves[i]).all():
            stats["no_data"] += 1
            continue
        near = np.abs(days - day) <= window
        block = curves[near]
        finite = np.isfinite(block)
        count = finite.sum(axis=0)
        total = np.where(finite, block, 0.0).sum(axis=0)
        c = np.full(block.shape[1], np.nan)
        np.divide(total, count, out=c, where=count > 0)
        j = int(np.nanargmax(c))
        far = np.abs(shifts - shifts[j]) >= 60
        rival = np.nanmax(c[far]) if np.isfinite(c[far]).any() else -np.inf
        if c[j] >= min_score and c[j] - rival >= margin:
            out.setdefault(int(day), int(shifts[j]))
            stats["aligned"] += 1
        else:
            stats["ambiguous"] += 1
    return out, dict(stats)


def _daily_local(a, folder, prefix, getter):
    """One local-time daily series, as ``(seconds, value)`` columns."""
    t, v = [], []
    for f in _files(a, folder, prefix):
        try:
            rows = json.loads(a.read(f))
        except ValueError:
            continue
        for r in rows:
            try:
                d, val = getter(r)
            except (KeyError, TypeError, ValueError):
                continue
            if val:
                t.append(d)
                v.append(val)
    t = np.array(t, np.int64)
    return dict(t0=t, t1=t, value=np.array(v, np.float32), src=np.zeros(len(t), np.int32))


def _mdy(s):
    """'03/13/20' -> seconds of that (local) date, noon."""
    mo, d, y = s.split("/")
    return (dt.date(2000 + int(y), int(mo), int(d)).toordinal() - EPOCH_ORD) * 86400 + 43200


def _rhr(a):
    """Resting heart rate, on the local clock."""
    return _daily_local(a, "Physical Activity", "resting_heart_rate-",
                        lambda r: (_mdy(r["dateTime"][:8]), float(r["value"]["value"] or 0)))


def _weight(a, ex):
    # Fitbit writes weight in pounds in the json files, whatever the account unit
    """Body weight in kilograms. The files store pounds."""
    w = _daily_local(a, "Personal & Account", "weight-", lambda r: (_mdy(r["date"]), float(r["weight"]) * 0.45359237))
    return w


def _profile(a, ex):
    """Birth date, sex, and height from the profile csv."""
    import csv
    import io
    u = ex.userdata
    f = [n for n in a.names if n.endswith("Personal & Account/Profile.csv") and "__MACOSX" not in n]
    if not f:
        return
    row = next(csv.DictReader(io.StringIO(a.read(f[0]).decode("utf-8-sig"))), {})
    u["dob"] = row.get("date_of_birth") or None
    u["sex"] = (row.get("gender") or "").lower() or None
    try:
        h = float(row.get("height"))
        u["height_cm"] = h * 2.54 if row.get("height_unit") not in (None, "METRIC") else h
    except (TypeError, ValueError):
        u["height_cm"] = None
    u["profile_timezone"] = row.get("timezone")     # current setting only, not used as evidence
    w = ex.records["weight"]
    if len(w["t0"]):
        u["weight_kg"] = round(float(w["value"][int(np.argmax(w["t0"]))]), 1)
    try:
        pw = float(row.get("weight"))
        if u.get("weight_kg") and abs(pw - u["weight_kg"]) / pw > 0.3:
            ex.warnings.append(f"latest weight {u['weight_kg']} kg (from lb) differs from profile {pw}: check units")
    except (TypeError, ValueError):
        pass
    u["export_file"] = a.path


def _exercises(a):
    """Workout dicts from the exercise json files."""
    rows = []
    for f in _files(a, "Physical Activity", "exercise-"):
        try:
            rows += json.loads(a.read(f))
        except ValueError:
            continue
    out = []
    for r in rows:
        st = r.get("startTime")
        if not st:
            continue
        try:
            mo, d, y = st[:8].split("/")
            t = (dt.datetime(2000 + int(y), int(mo), int(d), int(st[9:11]), int(st[12:14]), int(st[15:17]))
                 - dt.datetime(1970, 1, 1)).total_seconds()
        except (ValueError, IndexError):
            continue
        dur = (r.get("activeDuration") or r.get("duration") or 0) / 1000
        dist = r.get("distance")
        unit = (r.get("distanceUnit") or "").lower()
        f = {"kilometer": 1000, "mile": 1609.344, "meter": 1}.get(unit)
        out.append({"t_local": int(t), "duration_s": dur, "type": r.get("activityName") or "",
                    "distance_m": dist * f if dist is not None and f else None,
                    "calories_kcal": r.get("calories"), "avg_hr": r.get("averageHeartRate"),
                    "steps": r.get("steps")})
    return out


def prepare(ex):
    """Workout rows for :func:`mhealthdata.export.write` (Fitbit workout times are local).

    Parameters
    ----------
    ex
        Parsed Fitbit export. ``workout_rows`` is set on it.

    Returns
    -------
    None
    """
    from mhealthdata import tz as tzm
    names = {v: k for k, v in tzm.TZ_SRC.items()}
    fmt = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    def workout_rows(idate, tz, tz_src):
        """Workout rows for the export writer. Times stay on the local clock."""
        rows = []
        for w in ex.workouts:
            tl, te = w["t_local"], w["t_local"] + int(w["duration_s"])
            i = tl // 86400 + EPOCH_ORD - int(idate[0])
            off = int(tz[i]) if 0 <= i < len(tz) and tz[i] != tzm.TZ_NONE else None
            rows.append({
                "start_local": fmt(tl), "end_local": fmt(te),
                "start_utc": fmt(tl - off * 60) if off is not None else "",
                "end_utc": fmt(te - off * 60) if off is not None else "",
                "tz_offset_min": off if off is not None else "",
                "tz_src": names[int(tz_src[i])] if off is not None else "",
                "type": w["type"], "duration_min": round(w["duration_s"] / 60, 2),
                "distance_m": "" if w["distance_m"] is None else round(w["distance_m"], 1),
                "calories_kcal": "" if w["calories_kcal"] is None else w["calories_kcal"],
                "avg_hr": "" if w["avg_hr"] is None else w["avg_hr"],
                "source": "Fitbit", "device": "Fitbit", "device_class": "wearable", "has_route": "no",
            })
        rows.sort(key=lambda x: x["start_local"])
        return rows

    ex.workout_rows = workout_rows
    ex.day_places = None


def process(path, out_dir, user=None, localize=False, tz_file=None, dtype="uint8", **kw):
    """Fitbit export -> ``out_dir`` (same files as Apple Health).

    Parameters
    ----------
    path : str
        Fitbit zip or folder.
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
    from mhealthdata.parsers import FitbitLoader
    return FitbitLoader(path).save(out_dir, user=user, localize=localize, tz_file=tz_file, dtype=dtype)
