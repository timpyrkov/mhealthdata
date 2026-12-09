# -*- coding: utf-8 -*-
"""
Google Health Takeout reader (formerly Google Fit), zip or extracted folder.

Clocks:

- **steps**, **bpm**: time-series ``timestamp`` values end in ``Z`` and are UTC.
- **sleep**: stage rows are UTC and carry ``start_utc_offset``. A sleep session
  whose own offset is a real zone (anything other than ``+00:00``) is UTC too.
  Older sessions are stamped ``+00:00`` while the clock face is local; those are
  shifted with the offset of a nearby stage or exercise, then stored as UTC.

The daily offset is that stamp (``tz_src = record``). Workout GPS fills days the
stamp missed. The three minute tracks share one clock, so ``tz_fix`` is not run.
Heart-rate variability from this export is an RMSSD, and the ``hrv`` array is
left empty so it is not mixed with Apple Health's SDNN.

Each ``data source`` (Charge 6, MobileTrack, Aria, …) is its own device.
Sleep and exercises name no device; a session is charged to the wearable with
the most heart-rate samples while it was open.
"""

import csv
import io
import re
from collections import Counter, defaultdict

import numpy as np

from mhealthdata.parsers import Archive
from mhealthdata.export import Export, SourceIndex
from mhealthdata.applehealth import _safe_name

EPOCH_ORD = 719163
SLEEP_STAGE = {
    "AWAKE": 1, "RESTLESS": 4, "ASLEEP": 6, "LIGHT": 5, "DEEP": 7, "REM": 3,
    "UNSPECIFIED": 2, "UNKNOWN": 2,
}
_ASLEEP = 6

_RX_SERIES = re.compile(
    rb"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.\d+)?Z,([^,\r\n]*),([^\r\n]+)")
_RX_GPS = re.compile(
    rb"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.\d+)?Z,"
    rb"(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?),[^,\r\n]*,([^\r\n]*)")
_RX_OFF = re.compile(r"([+-])(\d{2}):(\d{2})")
_WEARABLE = ("charge", "flex", "inspire", "versa", "ionic", "alta", "blaze", "surge",
             "pixel watch", "aria", "fitbit")


def _days_from_civil(y, m, d):
    """Days since 1970-01-01 (H. Hinnant's algorithm)."""
    y = y - (m <= 2)
    era = np.floor_divide(y, 400)
    yoe = y - era * 400
    doy = (153 * (m + np.where(m > 2, -3, 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def _ordinal(unix):
    """Unix seconds to a day ordinal."""
    return unix // 86400 + EPOCH_ORD


def _unix(text):
    """'2024-04-08T21:00:00Z' -> unix seconds. The clock face is what is stored."""
    if not text or len(text) < 19:
        return -1
    try:
        return int(np.datetime64(text[:19], "s").astype(np.int64))
    except ValueError:
        return -1


def _offset_minutes(text):
    """'+02:00' -> 120. Blank or unreadable -> None. '+00:00' -> 0."""
    m = _RX_OFF.fullmatch((text or "").strip())
    if m is None:
        return None
    sign = -1 if m.group(1) == "-" else 1
    return sign * (int(m.group(2)) * 60 + int(m.group(3)))


def _activity(name):
    """Walks are renamed ``Walk`` so the shared writer leaves them out."""
    low = (name or "").strip().lower()
    if low in ("walk", "walking") or low.endswith(" walk") or "walking" in low:
        return "Walk"
    return (name or "").strip() or "Workout"


def _classify(name):
    """Data-source name to ``mobile``, ``wearable``, or ``mobapp``."""
    n = name.lower()
    if "mobiletrack" in n or n in ("phone", "iphone"):
        return "mobile"
    if "health connect" in n or n in ("google health app", "google fit"):
        return "mobapp"
    if any(bit in n for bit in _WEARABLE):
        return "wearable"
    if re.search(r"\b(sense|scale|band|watch)\b", n):
        return "wearable"
    return "mobapp"


def _num(text):
    """A float, or None when the text is empty or not a number."""
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


class _Sources(SourceIndex):
    """Data-source index for one Google Health Takeout."""

    def get(self, name, cls=None):
        """Source index for this name, creating the entry on first use."""
        return super().get((name or "").strip() or "unknown", cls)

    def _new(self, name, cls):
        """Source entry named after the data source; class from the name unless given."""
        return {
            "source": name, "device": name, "manufacturer": "", "model": "",
            "cls": _classify(name) if cls is None else cls, "dev": _safe_name(name), "rule": "data source",
        }

    def wearable_ids(self):
        """Indexes of sources whose class is wearable."""
        return [i for i, s in enumerate(self.list) if s["cls"] == "wearable"]


def _empty():
    """Empty ``t0``, ``t1``, ``value``, and ``src`` columns."""
    return dict(t0=np.zeros(0, np.int64), t1=np.zeros(0, np.int64),
                value=np.zeros(0, np.float32), src=np.zeros(0, np.int32))


def _names(a, pred):
    """Archive member names that match ``pred``, skipping macOS metadata."""
    return sorted(n for n in a.names if "__MACOSX" not in n and not n.endswith("/") and pred(n))


def _base(n):
    """File name with the directories removed."""
    return n.rsplit("/", 1)[-1]


def is_googlehealth_export(path):
    """True when ``path`` holds a Google Health Takeout (zip or folder).

    Parameters
    ----------
    path : str
        Takeout zip or folder.

    Returns
    -------
    bool
    """
    try:
        a = Archive(path)
    except Exception:
        return False
    try:
        def hit(n):
            b = _base(n)
            return (b.startswith("steps_") or b.startswith("heart_rate_")
                    or b.startswith("UserSleeps") or b.startswith("UserExercises")) and b.endswith(".csv")
        return any(("Google Health" in n or "Physical Activity_GoogleData" in n
                    or "Health Fitness Data_GoogleData" in n) and hit(n) for n in a.names)
    finally:
        a.close()


def parse_export(path, progress=False):
    """Read a Google Health Takeout into the platform-neutral structure.

    Parameters
    ----------
    path : str
        Takeout zip or folder.
    progress : bool, default False
        Show a progress bar while reading.

    Returns
    -------
    mhealthdata.export.Export
        Records, sources, clocks, and time-zone evidence.
    """
    a = Archive(path)
    ex = Export("googlehealth", {"steps": "UTC", "sleep": "UTC", "bpm": "UTC"})
    try:
        _parse(a, ex, progress)
    finally:
        a.close()
    return ex


def _progress(files, progress, desc):
    """Wrap ``files`` in a progress bar when ``progress`` is set."""
    if not progress or not files:
        return files
    from tqdm import tqdm
    return tqdm(files, desc=desc, unit="file", leave=False)


def _parse(a, ex, progress):
    """Fill one export from the Takeout csv files."""
    srcs = _Sources()
    ex.sources = srcs.list

    steps = _read_series(a, srcs, lambda n: _base(n).startswith("steps_") and "/Steps/" in n,
                         progress, "steps")
    bpm = _read_series(a, srcs, lambda n: _base(n).startswith("heart_rate_") and "/Heart Rate/" in n,
                       progress, "heart rate")
    ex.records["steps"] = _finish_series(steps, span=60, mean=False)
    ex.records["bpm"] = _finish_series(bpm, span=0, mean=True)

    stages, sessions = _read_sleep(a, ex)
    exercises = _read_exercises(a)
    votes = defaultdict(Counter)
    _vote_stages(votes, stages)
    _vote_spans(votes, exercises)
    # Session rows that already have stages must not vote: a +00:00 there is a
    # missing offset, and the stage rows carry the real one.
    _vote_spans(votes, [s for s in sessions if s["trusted"] and not s["has_stages"]])
    known = _majority(votes)

    shifted = left = 0
    for s in sessions:
        if s["trusted"] or s["has_stages"]:
            continue
        off = _nearby(known, _ordinal(s["t0"]))
        if off is None:
            left += 1
            continue
        s["t0"] -= off * 60
        s["t1"] -= off * 60
        s["off"] = off
        s["trusted"] = True
        s["shifted"] = True
        shifted += 1
    _vote_spans(votes, [s for s in sessions if s.get("shifted")])
    ex.tz_evidence = [("record", _majority(votes))]
    ex.run_info["sleep_classic_shifted"] = shifted
    if left:
        ex.warnings.append(
            f"{left} sleep sessions stamped +00:00 had no nearby offset; left on the stamped clock")

    ex.records["sleep"] = _sleep_records(stages, sessions, srcs, ex.records["bpm"], ex.records["steps"])
    ex.workouts = _assign_workouts(exercises, srcs, ex.records["bpm"], ex.records["steps"])
    ex.records["rhr"] = _daily_series(
        a, srcs, "daily_resting_heart_rate.csv", "beats per minute", ex.records["bpm"])
    ex.records["weight"] = _weight(a, srcs)
    ex.records["hrv"] = _empty()
    ex.gps = _read_gps(a)
    _profile(a, ex)
    _tally(ex)
    ex.run_info.update(workouts=len(ex.workouts),
                       sleep_sessions=len(sessions),
                       sleep_stage_rows=0 if stages is None else int(len(stages["t0"])))
    ex.userdata["export_file"] = a.path


def _read_series(a, srcs, pred, progress, desc):
    """Per-file minute bins: (t, sum, count, src) for one time series."""
    parts = []
    for n in _progress(_names(a, pred), progress, desc):
        got = _RX_SERIES.findall(a.read(n))
        if not got:
            continue
        sec, val, src = _unpack(got, srcs)
        if len(sec) == 0:
            continue
        parts.append(_bin_minutes(sec, val, src))
    return parts


def _unpack(matches, srcs):
    """Parsed minute rows to time, value, and source arrays."""
    n = len(matches)
    y = np.empty(n, np.int64)
    mo = np.empty(n, np.int64)
    d = np.empty(n, np.int64)
    hh = np.empty(n, np.int64)
    mi = np.empty(n, np.int64)
    ss = np.empty(n, np.int64)
    val = np.empty(n, np.float64)
    src = np.empty(n, np.int32)
    for i, t in enumerate(matches):
        y[i], mo[i], d[i] = int(t[0]), int(t[1]), int(t[2])
        hh[i], mi[i], ss[i] = int(t[3]), int(t[4]), int(t[5])
        try:
            val[i] = float(t[6])
        except ValueError:
            val[i] = 0.0
        src[i] = srcs.get(t[7].decode("utf-8", "replace").strip())
    ok = (y >= 2000) & (y <= 2100) & (val > 0)
    sec = _days_from_civil(y, mo, d) * 86400 + hh * 3600 + mi * 60 + ss
    return sec[ok], val[ok], src[ok]


def _bin_minutes(sec, val, src):
    """Sum ``val`` on each (minute, source)."""
    minute = np.asarray(sec) // 60
    src = np.asarray(src, np.int32)
    val = np.asarray(val, np.float64)
    order = np.lexsort((minute, src))
    minute, val, src = minute[order], val[order], src[order]
    change = np.empty(len(minute), bool)
    change[0] = True
    change[1:] = (minute[1:] != minute[:-1]) | (src[1:] != src[:-1])
    idx = np.flatnonzero(change)
    counts = np.diff(np.append(idx, len(minute)))
    return minute[idx] * 60, np.add.reduceat(val, idx), counts, src[idx]


def _finish_series(parts, span, mean):
    """Join per-file minute bins into ``t0``, ``t1``, ``value``, and ``src``."""
    if not parts:
        return _empty()
    t = np.concatenate([p[0] for p in parts])
    sums = np.concatenate([p[1] for p in parts])
    counts = np.concatenate([p[2] for p in parts])
    src = np.concatenate([p[3] for p in parts])
    t, sums, counts, src = _merge_bins(t, sums, counts, src)
    value = sums / np.maximum(counts, 1) if mean else sums
    t1 = t + span if span else t
    return dict(t0=t.astype(np.int64), t1=t1.astype(np.int64),
                value=value.astype(np.float32), src=src.astype(np.int32))


def _merge_bins(t, sums, counts, src):
    """Sum bins that land on the same minute, keeping one source."""
    order = np.lexsort((t, src))
    t, sums, counts, src = t[order], sums[order], counts[order], src[order]
    change = np.empty(len(t), bool)
    change[0] = True
    change[1:] = (t[1:] != t[:-1]) | (src[1:] != src[:-1])
    idx = np.flatnonzero(change)
    return (t[idx], np.add.reduceat(sums, idx), np.add.reduceat(counts, idx), src[idx])


def _csv_rows(a, pred):
    """Rows from every csv member that matches ``pred``."""
    rows = []
    for n in _names(a, pred):
        try:
            text = a.read(n).decode("utf-8-sig")
        except UnicodeError:
            continue
        rows.extend(csv.DictReader(io.StringIO(text)))
    return rows


def _read_sleep(a, ex):
    """Stage rows, and one dict per sleep session (``trusted`` means the times are UTC)."""
    stage_rows = _csv_rows(a, lambda n: _base(n).startswith("UserSleepStages") and n.endswith(".csv"))
    session_rows = _csv_rows(a, lambda n: _base(n).startswith("UserSleeps") and n.endswith(".csv"))
    sid_of = {}

    def sid_index(text):
        """Stable index of one sleep-session id."""
        text = text or ""
        i = sid_of.get(text)
        if i is None:
            i = sid_of[text] = len(sid_of)
        return i

    t0, t1, code, sid, off = [], [], [], [], []
    unknown = set()
    for row in stage_rows:
        a0, a1 = _unix(row.get("sleep_stage_start")), _unix(row.get("sleep_stage_end"))
        c = SLEEP_STAGE.get((row.get("sleep_stage_type") or "").strip().upper())
        o = _offset_minutes(row.get("start_utc_offset"))
        if c is None:
            name = (row.get("sleep_stage_type") or "").strip()
            if name and name.upper() not in unknown:
                unknown.add(name.upper())
            continue
        if a0 < 0 or a1 <= a0 or a1 - a0 > 86400 or o is None:
            continue
        t0.append(a0)
        t1.append(a1)
        code.append(c)
        sid.append(sid_index(row.get("sleep_id")))
        off.append(o)
    if unknown:
        ex.warnings.append("unknown sleep stage: " + ", ".join(sorted(unknown)))
    stages = None
    if t0:
        stages = dict(t0=np.array(t0, np.int64), t1=np.array(t1, np.int64),
                      code=np.array(code, np.int16), sid=np.array(sid, np.int32),
                      off=np.array(off, np.int32))

    sessions = []
    seen = set()
    staged = set(stages["sid"].tolist()) if stages is not None else set()
    for row in session_rows:
        key = row.get("sleep_id")
        if key in seen:
            continue
        seen.add(key)
        a0, a1 = _unix(row.get("sleep_start")), _unix(row.get("sleep_end"))
        o = _offset_minutes(row.get("start_utc_offset"))
        if a0 < 0 or a1 <= a0 or a1 - a0 > 86400:
            continue
        i = sid_index(key)
        # +00:00 on a session is how the old export writes "no offset", and the
        # clock face is local. Sessions that also have stages are not used:
        # the stage rows are the UTC record.
        sessions.append({
            "sid": i, "t0": a0, "t1": a1, "off": 0 if o is None else o,
            "has_stages": i in staged, "trusted": o is not None and o != 0,
        })
    return stages, sessions


def _vote_stages(votes, stages):
    """One vote per session per local day, so a long night does not drown one exercise."""
    if stages is None:
        return
    seen = set()
    local = stages["t0"] + stages["off"].astype(np.int64) * 60
    day = _ordinal(local)
    for sid, d, o in zip(stages["sid"].tolist(), day.tolist(), stages["off"].tolist()):
        key = (sid, int(d))
        if key in seen:
            continue
        seen.add(key)
        votes[int(d)][int(o)] += 1


def _vote_spans(votes, rows):
    """Count each session's offset on the days it covers."""
    for r in rows:
        off = r.get("off")
        if off is None or not r.get("trusted", True):
            continue
        a = int(_ordinal(r["t0"] + off * 60))
        b = int(_ordinal(r["t1"] - 1 + off * 60))
        for d in range(a, b + 1):
            votes[d][int(off)] += 1


def _majority(votes):
    """The offset with the most votes, or None when the day has none."""
    return {d: c.most_common(1)[0][0] for d, c in votes.items() if c}


def _nearby(known, day):
    """Nearest known offset, looking at most one day away."""
    for d in (int(day), int(day) + 1, int(day) - 1):
        if d in known:
            return known[d]
    return None


def _sleep_records(stages, sessions, srcs, bpm, steps):
    """Stage rows where a night has them, otherwise the session painted asleep."""
    rows_t0, rows_t1, rows_v, rows_span = [], [], [], []
    span_t0, span_t1 = [], []
    used = set()
    if stages is not None:
        for sid in np.unique(stages["sid"]):
            m = stages["sid"] == sid
            used.add(int(sid))
            span = len(span_t0)
            span_t0.append(int(stages["t0"][m].min()))
            span_t1.append(int(stages["t1"][m].max()))
            rows_t0.extend(stages["t0"][m].tolist())
            rows_t1.extend(stages["t1"][m].tolist())
            rows_v.extend(stages["code"][m].tolist())
            rows_span.extend([span] * int(m.sum()))
    for s in sessions:
        if s["sid"] in used:
            continue
        span = len(span_t0)
        span_t0.append(s["t0"])
        span_t1.append(s["t1"])
        rows_t0.append(s["t0"])
        rows_t1.append(s["t1"])
        rows_v.append(_ASLEEP)
        rows_span.append(span)
    if not rows_t0:
        return _empty()
    who = _assign_many(span_t0, span_t1, bpm, steps, srcs)
    src = np.array([who[i] for i in rows_span], np.int32)
    return dict(t0=np.array(rows_t0, np.int64), t1=np.array(rows_t1, np.int64),
                value=np.array(rows_v, np.float32), src=src)


def _sorted_points(rec):
    """Points of one record in time order."""
    t, src = rec["t0"], rec["src"]
    if len(t) == 0:
        return t, src
    order = np.argsort(t, kind="mergesort")
    return t[order], src[order]


def _assign_many(t0, t1, bpm, steps, srcs):
    """Wearable with the most heart-rate samples in each interval, else steps, else a bucket."""
    if not t0:
        return []
    wear = srcs.wearable_ids()
    bp = _sorted_points(bpm)
    st = _sorted_points(steps)
    out = []
    for a, b in zip(t0, t1):
        i = _mode_src(bp, a, b, wear)
        if i is None:
            i = _mode_src(st, a, b, wear)
        if i is None:
            i = _mode_src(st, a, b, None)
        if i is None:
            i = srcs.get("Google Health", cls="wearable")
        out.append(i)
    return out


def _mode_src(points, t0, t1, allowed):
    """``points`` is (times, src) sorted by time. ``allowed`` None means every source."""
    pt, ps = points
    if len(pt) == 0:
        return None
    i0 = int(np.searchsorted(pt, t0, "left"))
    i1 = int(np.searchsorted(pt, t1, "left"))
    if i1 <= i0:
        return None
    window = ps[i0:i1]
    if allowed is not None:
        if len(allowed) == 0:
            return None
        window = window[np.isin(window, np.asarray(allowed, np.int32))]
    if len(window) == 0:
        return None
    vals, cnt = np.unique(window, return_counts=True)
    return int(vals[int(np.argmax(cnt))])


def _read_exercises(a):
    """Read the exercise sessions."""
    rows = []
    for row in _csv_rows(a, lambda n: _base(n).startswith("UserExercises") and n.endswith(".csv")):
        a0, a1 = _unix(row.get("exercise_start")), _unix(row.get("exercise_end"))
        off = _offset_minutes(row.get("utc_offset"))
        if a0 < 0 or a1 <= a0 or off is None:
            continue
        dist = _num(row.get("tracker_total_distance_mm"))
        if dist is None:
            dist = _num(row.get("manually_logged_total_distance_mm"))
        cal = _num(row.get("tracker_total_calories"))
        if cal is None:
            cal = _num(row.get("manually_logged_total_calories"))
        rows.append({
            "t0": a0, "t1": a1, "off": off, "trusted": True,
            "type": _activity(row.get("activity_name")),
            "distance_m": None if dist is None else dist / 1000.0,
            "calories_kcal": cal,
            "avg_hr": _num(row.get("tracker_avg_heart_rate")),
            "max_hr": _num(row.get("tracker_peak_heart_rate")),
        })
    return rows


def _assign_workouts(exercises, srcs, bpm, steps):
    """Give each exercise the wearable that was measuring heart rate then."""
    who = _assign_many([e["t0"] for e in exercises], [e["t1"] for e in exercises], bpm, steps, srcs)
    out = []
    for e, i in zip(exercises, who):
        s = srcs.list[i]
        w = dict(e)
        w["source"] = s["source"]
        w["device"] = s["dev"]
        w["device_class"] = s["cls"]
        out.append(w)
    return out


def _dominant_wearable(bpm, wearable_ids):
    """UTC day ordinal -> source index with the most heart-rate minutes."""
    if len(bpm["t0"]) == 0 or not wearable_ids:
        return {}
    m = np.isin(bpm["src"], np.asarray(wearable_ids, np.int32))
    if not m.any():
        return {}
    day = _ordinal(bpm["t0"][m]).astype(np.int64)
    src = bpm["src"][m].astype(np.int64)
    key = (day << 20) | src
    uniq, cnt = np.unique(key, return_counts=True)
    best = {}
    for k, c in zip(uniq.tolist(), cnt.tolist()):
        d, s = int(k >> 20), int(k & ((1 << 20) - 1))
        prev = best.get(d)
        if prev is None or c > prev[0]:
            best[d] = (c, s)
    return {d: s for d, (c, s) in best.items()}


def _daily_series(a, srcs, filename, column, bpm):
    """One daily column, attributed to the wearable that recorded heart rate."""
    rows = _csv_rows(a, lambda n: _base(n) == filename)
    if not rows:
        return _empty()
    dom = _dominant_wearable(bpm, srcs.wearable_ids())
    t0, val, src = [], [], []
    for row in rows:
        t = _unix(row.get("timestamp"))
        v = _num(row.get(column))
        if t < 0 or v is None or v <= 0:
            continue
        day = int(_ordinal(t))
        i = dom.get(day)
        if i is None:
            i = srcs.get(row.get("data source"))
        t0.append(t)
        val.append(v)
        src.append(i)
    if not t0:
        return _empty()
    t0 = np.array(t0, np.int64)
    return dict(t0=t0, t1=t0, value=np.array(val, np.float32), src=np.array(src, np.int32))


def _weight(a, srcs):
    """Weight records."""
    rows = _csv_rows(a, lambda n: _base(n) == "weight.csv" and "/Weight/" in n)
    t0, val, src = [], [], []
    for row in rows:
        t = _unix(row.get("timestamp"))
        grams = _num(row.get("weight grams"))
        if t < 0 or grams is None or grams <= 0:
            continue
        t0.append(t)
        val.append(grams / 1000.0)
        src.append(srcs.get(row.get("data source")))
    if not t0:
        return _empty()
    t0 = np.array(t0, np.int64)
    return dict(t0=t0, t1=t0, value=np.array(val, np.float32), src=np.array(src, np.int32))


def _read_gps(a):
    """Route points from the Takeout."""
    sec, lat, lon = [], [], []
    for n in _names(a, lambda name: _base(name).startswith("gps_location_") and name.endswith(".csv")):
        for t in _RX_GPS.findall(a.read(n)):
            y, mo, d = int(t[0]), int(t[1]), int(t[2])
            if not (2000 <= y <= 2100):
                continue
            try:
                la, lo = float(t[6]), float(t[7])
            except ValueError:
                continue
            if abs(la) > 90 or abs(lo) > 180:
                continue
            sec.append(int(_days_from_civil(y, mo, d)) * 86400 + int(t[3]) * 3600 + int(t[4]) * 60 + int(t[5]))
            lat.append(la)
            lon.append(lo)
    if not sec:
        return []
    sec = np.array(sec, np.int64)
    lat = np.array(lat, np.float64)
    lon = np.array(lon, np.float64)
    day = _ordinal(sec)
    out = []
    for d in np.unique(day):
        m = day == d
        out.append({
            "day": int(d), "t0": int(sec[m].min()), "t1": int(sec[m].max()) + 1,
            "lat": float(np.median(lat[m])), "lon": float(np.median(lon[m])), "n": int(m.sum()),
        })
    return out


def _profile(a, ex):
    """Birth date, sex, and height from the profile."""
    u = ex.userdata
    rows = _csv_rows(a, lambda n: _base(n) == "user_profile.csv")
    row = rows[0] if rows else {}
    if not row:
        demo = _csv_rows(a, lambda n: _base(n) == "UserDemographicData.csv")
        demo = {r.get("setting_name"): r.get("setting_value") for r in demo}
        row = {"gender": demo.get("sex"), "timezone": demo.get("timezone")}
    dob = (row.get("birthday") or "").strip()
    u["dob"] = dob or None
    g = (row.get("gender") or "").strip().upper()
    if g.startswith("SEX_"):
        g = g[4:]
    u["sex"] = {"MALE": "male", "FEMALE": "female", "M": "male", "F": "female"}.get(g, g.lower() or None)
    u["profile_timezone"] = (row.get("timezone") or "").strip() or None
    h = _csv_rows(a, lambda n: _base(n) == "height.csv")
    if h:
        mm = _num(h[-1].get("height millimeters"))
        if mm is not None and mm > 0:
            u["height_cm"] = mm / 10.0
    w = ex.records["weight"]
    if len(w["t0"]):
        u["weight_kg"] = round(float(w["value"][int(np.argmax(w["t0"]))]), 1)


def _tally(ex):
    """Record counts on each source."""
    for s in ex.sources:
        s["n"] = Counter()
    for track, rec in ex.records.items():
        if len(rec["src"]) == 0:
            continue
        for i, c in zip(*np.unique(rec["src"], return_counts=True)):
            ex.sources[int(i)]["n"][track] += int(c)


def _f(v, nd):
    """Rounded float as text, or an empty string when the value is missing."""
    if v is None:
        return ""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return ""
    return "" if v != v else round(v, nd)


def prepare(ex):
    """GPS evidence, workout rows and per-day zone names for :func:`mhealthdata.export.write`.

    Parameters
    ----------
    ex
        Parsed Takeout. Route evidence, ``workout_rows``, and ``day_places`` are set on it.

    Returns
    -------
    None
    """
    import datetime as dt
    from mhealthdata import tz as tzm, parsers
    for g in ex.gps:
        g["zone"] = parsers.gps_zone(g["lat"], g["lon"]) or ""
    placed = [g for g in ex.gps if g["zone"]]
    for g, (cc, city) in zip(placed, parsers.gps_places([(g["lat"], g["lon"]) for g in placed])):
        g["country"], g["city"] = cc, city
    gps_days = {}
    for g in placed:
        off = tzm.zone_offset(g["zone"], g["day"])
        if off is not None:
            gps_days[g["day"]] = off
    ex.tz_evidence.append(("gps", gps_days))
    fmt = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    def _route(w):
        """Route summary stored on one workout."""
        for g in ex.gps:
            if w["t0"] < g["t1"] and g["t0"] < w["t1"]:
                return g
        return None

    def workout_rows(idate, tz, tz_src):
        """Workout rows for the export writer."""
        rows = []
        for w in ex.workouts:
            r = _route(w) or {}
            off = w["off"]
            rows.append({
                "start_utc": fmt(w["t0"]), "end_utc": fmt(w["t1"]),
                "start_local": fmt(w["t0"] + off * 60),
                "end_local": fmt(w["t1"] + off * 60),
                "tz_offset_min": off, "tz_src": "record", "tz_name": r.get("zone") or "",
                "type": w["type"], "duration_min": round((w["t1"] - w["t0"]) / 60, 2),
                "distance_m": _f(w["distance_m"], 1), "calories_kcal": _f(w["calories_kcal"], 1),
                "avg_hr": _f(w["avg_hr"], 1), "max_hr": _f(w["max_hr"], 1),
                "source": w["source"], "device": w["device"], "device_class": w["device_class"],
                "has_route": "yes" if r else "no",
                "country": r.get("country") or "", "city": r.get("city") or "",
            })
        rows.sort(key=lambda x: x["start_utc"])
        return rows

    def day_places(idate, tz, tz_src, tz_file):
        """Zone name for each day that has a route or a stamped offset."""
        i0, n = int(idate[0]), len(idate)
        out = {}
        for g in placed:
            i = g["day"] - i0
            if 0 <= i < n:
                zc, zcity = parsers.zone_place(g["zone"])
                out[i] = (g["zone"], g.get("country") or zc, g.get("city") or zcity, "gps")
        if tz_file is not None:
            for day, e in tzm.tz_file_days(tz_file, idate).items():
                zc, zcity = parsers.zone_place(e["tz"])
                out[day - i0] = (e["tz"], e.get("country") or zc, e.get("city") or zcity, "file")
        return out

    ex.workout_rows = workout_rows
    ex.day_places = day_places


def process(path, out_dir, user=None, localize=False, tz_file=None, progress=False, dtype="uint8", **kw):
    """Google Health Takeout -> ``out_dir`` (same files as the other platforms).

    Parameters
    ----------
    path : str
        Takeout zip or folder.
    out_dir : str
        Folder for the npz files.
    user : str, optional
        Name recorded in the summary.
    localize : bool, default False
        Put every track on local time.
    tz_file : str, optional
        ``motionscope_locations_v1`` file.
    progress : bool, default False
        Show a progress bar while reading.
    dtype : {"uint8", "uint16"}, default "uint8"
        Type of steps, bpm, rhr, hrv and weight; values are clipped to its range. sleep is always uint8.

    Returns
    -------
    dict
        The run summary from :func:`mhealthdata.export.write`.
    """
    from mhealthdata.parsers import GoogleHealthLoader
    return GoogleHealthLoader(path, progress=progress).save(
        out_dir, user=user, localize=localize, tz_file=tz_file, dtype=dtype)
