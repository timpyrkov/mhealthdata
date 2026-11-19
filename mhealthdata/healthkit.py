# -*- coding: utf-8 -*-
"""
Streaming Apple HealthKit parser.

Reads ``export.xml`` (any name, e.g. ``Export.xml`` or ``exportación.xml``)
directly from the export zip with ``lxml.etree.iterparse``: memory stays small
whatever the size of the export. Only the record types needed downstream are
kept, as compact numpy columns.

All HealthKit timestamps are exact instants (``2024-04-11 05:26:00 +0200``),
so they are decoded to UTC seconds once; no time-zone guessing is involved.

>>> from mhealthdata.healthkit import parse_export
>>> hk = parse_export("~/Downloads/export.zip")
>>> hk.records["steps"]["t0"], hk.sources, hk.userdata
"""

import os
import re
import zipfile
import datetime as dt
import unicodedata
from collections import Counter, defaultdict

import numpy as np
from lxml import etree


# HealthKit type -> track name
RECORD_TYPES = {
    "HKQuantityTypeIdentifierStepCount": "steps",
    "HKQuantityTypeIdentifierHeartRate": "bpm",
    "HKCategoryTypeIdentifierSleepAnalysis": "sleep",
    "HKQuantityTypeIdentifierRestingHeartRate": "rhr",
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv",
    "HKQuantityTypeIdentifierBodyMass": "weight",
    "HKQuantityTypeIdentifierHeight": "height",
}

# Sleep values -> codes of mhealthdata.utils.sleep_stage_dict()
SLEEP_CODES = {
    "HKCategoryValueSleepAnalysisInBed": 2,             # no_stage
    "HKCategoryValueSleepAnalysisAwake": 1,             # awake
    "HKCategoryValueSleepAnalysisAsleep": 6,            # asleep (iOS < 16)
    "HKCategoryValueSleepAnalysisAsleepUnspecified": 6,  # asleep
    "HKCategoryValueSleepAnalysisAsleepCore": 5,        # light
    "HKCategoryValueSleepAnalysisAsleepDeep": 7,        # deep
    "HKCategoryValueSleepAnalysisAsleepREM": 3,         # rem
}

TIME_FORMAT = "%Y-%m-%d %H:%M:%S %z"


class HealthkitExport:
    """
    Result of :func:`parse_export`.

    Attributes
    ----------
    records : dict
        track -> dict of numpy columns ``t0``, ``t1`` (int64 UTC seconds),
        ``value`` (float32; sleep: stage code), ``src`` (int32 index into ``sources``).
    sources : list of dict
        One entry per distinct (sourceName, device name, manufacturer, model):
        keys ``source``, ``device``, ``manufacturer``, ``model``, ``n`` (record counts per track).
    tz_tags : dict
        UTC day ordinal -> Counter of HKTimeZone names seen on records starting that day.
    workouts : list of dict
        Raw workout attributes plus HKTimeZone and route file name, if any.
    userdata : dict
        Date of birth, sex, export date, export offset and so on.
    warnings : list of str
    """

    def __init__(self):
        self.records = {}
        self.sources = []
        self.tz_tags = defaultdict(Counter)
        self.workouts = []
        self.userdata = {}
        self.warnings = []


def find_export_xml(path):
    """
    Locate ``export.xml`` inside a zip, a folder holding a zip, or an extracted folder.

    Returns
    -------
    (zipfile.ZipFile or None, str)
        Open zip (or None for a plain file) and the member name / file path.
    """
    path = os.path.expanduser(str(path))
    if os.path.isdir(path):
        zips = sorted(f for f in os.listdir(path) if f.lower().endswith(".zip") and not f.startswith("."))
        xmls = [f for f in _xml_candidates(os.listdir(path))]
        if xmls:
            return None, os.path.join(path, xmls[0])
        sub = os.path.join(path, "apple_health_export")
        if os.path.isdir(sub) and list(_xml_candidates(os.listdir(sub))):
            return None, os.path.join(sub, list(_xml_candidates(os.listdir(sub)))[0])
        if len(zips) == 0:
            raise FileNotFoundError(f"No HealthKit export (zip or xml) in {path}")
        if len(zips) > 1:
            raise ValueError(f"Several zips in {path}: {zips}. Pass the zip path explicitly.")
        path = os.path.join(path, zips[0])
    if path.lower().endswith(".xml"):
        return None, path
    zf = zipfile.ZipFile(path)
    names = [n for n in zf.namelist() if n.count("/") <= 1]
    cands = [n for n in names if n.lower().endswith(".xml") and _is_export_xml(n.rsplit("/", 1)[-1])]
    if not cands:
        raise FileNotFoundError(f"No export xml in {path}")
    return zf, cands[0]


def _member_name(name):
    """Zip member name as text: zips without the UTF-8 flag are decoded as cp437 by Python."""
    try:
        name = name.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    return unicodedata.normalize("NFC", name)


def _is_export_xml(name):
    name = _member_name(name).lower()
    return name.endswith(".xml") and not name.endswith("_cda.xml") and not name.startswith(".")


def _xml_candidates(names):
    return sorted(n for n in names if _is_export_xml(n))


_offset_cache = {}


def _offset_seconds(s):
    """'+0200' -> 7200"""
    v = _offset_cache.get(s)
    if v is None:
        sign = -1 if s[0] == "-" else 1
        v = sign * (int(s[1:3]) * 3600 + int(s[3:5]) * 60)
        _offset_cache[s] = v
    return v


def _device_fields(dev):
    """Extract name, manufacturer and model from an HKDevice string."""
    out = {}
    if not dev:
        return out
    for key in ("name", "manufacturer", "model"):
        i = dev.find(key + ":")
        if i < 0:
            continue
        j = dev.find(",", i)
        if j < 0:
            j = dev.find(">", i)
        out[key] = dev[i + len(key) + 1: j if j >= 0 else None].strip()
    return out


class _Columns:
    """Append-only column store that flushes Python lists into numpy chunks."""

    CHUNK = 500_000

    def __init__(self):
        self.t0, self.t1, self.off, self.value, self.src = [], [], [], [], []
        self.chunks = []

    def add(self, t0, t1, off, value, src):
        self.t0.append(t0)
        self.t1.append(t1)
        self.off.append(off)
        self.value.append(value)
        self.src.append(src)
        if len(self.t0) >= self.CHUNK:
            self.flush()

    def flush(self):
        if not self.t0:
            return
        off = np.array(self.off, dtype=np.int64)
        t0 = np.array(self.t0, dtype="datetime64[s]").astype(np.int64) - off
        t1 = np.array(self.t1, dtype="datetime64[s]").astype(np.int64) - off
        self.chunks.append(dict(t0=t0, t1=t1,
                                value=np.array(self.value, dtype=np.float32),
                                src=np.array(self.src, dtype=np.int32)))
        self.t0, self.t1, self.off, self.value, self.src = [], [], [], [], []

    def result(self):
        self.flush()
        if not self.chunks:
            return dict(t0=np.zeros(0, np.int64), t1=np.zeros(0, np.int64),
                        value=np.zeros(0, np.float32), src=np.zeros(0, np.int32))
        return {k: np.concatenate([c[k] for c in self.chunks]) for k in self.chunks[0]}


def _iso(s):
    """'2024-04-11 05:26:00 +0200' -> ('2024-04-11T05:26:00', '+0200')"""
    return s[:10] + "T" + s[11:19], s[20:25]


def _unit_factor(track, unit):
    if track == "weight":
        return {"kg": 1.0, "g": 0.001, "lb": 0.45359237, "st": 6.35029318}.get(unit)
    if track == "height":
        return {"cm": 1.0, "m": 100.0, "mm": 0.1, "in": 2.54, "ft": 30.48}.get(unit)
    return 1.0


def parse_export(path, progress=False):
    """
    Stream a HealthKit export and keep only what mhealthdata needs.

    Parameters
    ----------
    path : str
        Export zip, folder holding a single zip, extracted ``apple_health_export``
        folder, or the xml file itself.
    progress : bool, default False
        Show a tqdm bar over the compressed/uncompressed bytes read.

    Returns
    -------
    HealthkitExport
    """
    zf, member = find_export_xml(path)
    hk = HealthkitExport()
    hk.userdata["export_file"] = os.path.abspath(os.path.expanduser(str(path)))
    hk.userdata["export_xml"] = _member_name(member.rsplit("/", 1)[-1])
    cols = defaultdict(_Columns)
    src_index = {}
    src_counts = defaultdict(Counter)
    unknown_sleep = Counter()
    bad_units = Counter()
    offsets = Counter()

    if zf is not None:
        info = zf.getinfo(member)
        total = info.file_size
        fh = zf.open(member)
    else:
        total = os.path.getsize(member)
        fh = open(member, "rb")

    bar = None
    if progress:
        import tqdm
        bar = tqdm.tqdm(total=total, unit="B", unit_scale=True, desc="export.xml")

    def tracked(f):
        # wrap file object to update progress bar
        class R:
            def read(self, n=-1):
                b = f.read(n)
                if bar is not None:
                    bar.update(len(b))
                return b
        return R()

    src = tracked(fh) if bar is not None else fh
    ctx = etree.iterparse(src, events=("end",), tag=("Record", "Workout", "Me", "ExportDate"),
                          huge_tree=True, recover=True, load_dtd=False, resolve_entities=False)
    try:
        for _, el in ctx:
            tag = el.tag
            if tag == "Record":
                track = RECORD_TYPES.get(el.get("type"))
                if track is not None:
                    _add_record(el, track, hk, cols, src_index, src_counts, unknown_sleep, bad_units, offsets)
            elif tag == "Workout":
                _add_workout(el, hk)
            elif tag == "Me":
                hk.userdata["dob"] = el.get("HKCharacteristicTypeIdentifierDateOfBirth") or None
                sex = el.get("HKCharacteristicTypeIdentifierBiologicalSex") or ""
                hk.userdata["sex"] = sex.replace("HKBiologicalSex", "").lower() or None
            elif tag == "ExportDate":
                hk.userdata["export_date"] = el.get("value")
            el.clear()
            while el.getprevious() is not None:
                del el.getparent()[0]
    finally:
        fh.close()
        if bar is not None:
            bar.close()
        if zf is not None:
            zf.close()

    for track in RECORD_TYPES.values():
        hk.records[track] = cols[track].result()
    for key, i in src_index.items():
        s = dict(zip(("source", "device", "manufacturer", "model"), key))
        s["n"] = dict(src_counts[i])
        hk.sources.append(s)

    _finish_userdata(hk, offsets)
    if unknown_sleep:
        hk.warnings.append(f"unknown sleep values ignored: {dict(unknown_sleep)}")
    if bad_units:
        hk.warnings.append(f"records with unknown units ignored: {dict(bad_units)}")
    return hk


def _add_record(el, track, hk, cols, src_index, src_counts, unknown_sleep, bad_units, offsets):
    s, e = el.get("startDate"), el.get("endDate") or el.get("startDate")
    if not s:
        return
    if track == "sleep":
        v = SLEEP_CODES.get(el.get("value"))
        if v is None:
            unknown_sleep[el.get("value")] += 1
            return
    else:
        try:
            v = float(el.get("value"))
        except (TypeError, ValueError):
            return
        if track in ("weight", "height"):
            f = _unit_factor(track, el.get("unit"))
            if f is None:
                bad_units[(track, el.get("unit"))] += 1
                return
            v *= f
    dev = _device_fields(el.get("device"))
    key = (el.get("sourceName") or "", dev.get("name", ""), dev.get("manufacturer", ""), dev.get("model", ""))
    i = src_index.get(key)
    if i is None:
        i = src_index[key] = len(src_index)
    src_counts[i][track] += 1
    a, oa = _iso(s)
    b, ob = _iso(e)
    off = _offset_seconds(oa)
    offsets[oa] += 1
    if ob != oa:  # rare: different offsets on start and end; shift end into start's offset
        b = str(np.datetime64(b) + np.timedelta64(off - _offset_seconds(ob), "s"))
    cols[track].add(a, b, off, v, i)
    for c in el:
        if c.tag == "MetadataEntry" and c.get("key") == "HKTimeZone":
            day = (np.datetime64(a, "s") - np.timedelta64(off, "s")).astype("datetime64[D]").astype(object).toordinal()
            hk.tz_tags[day][c.get("value")] += 1
            break


def _add_workout(el, hk):
    w = dict(el.attrib)
    for c in el:
        if c.tag == "MetadataEntry":
            k = c.get("key")
            if k == "HKTimeZone":
                w["HKTimeZone"] = c.get("value")
            elif k in ("HKIndoorWorkout", "HKWeatherTemperature", "HKWeatherHumidity", "HKElevationAscended"):
                w[k] = c.get("value")
        elif c.tag == "WorkoutRoute":
            for g in c:
                if g.tag == "FileReference":
                    w["route_file"] = g.get("path")
        elif c.tag == "WorkoutStatistics":
            ty = (c.get("type") or "").replace("HKQuantityTypeIdentifier", "")
            for k in ("sum", "average", "maximum"):
                if c.get(k) is not None:
                    w[f"stat_{ty}_{k}"] = c.get(k)
            w[f"stat_{ty}_unit"] = c.get("unit")
    s = w.get("startDate")
    if s:
        a, oa = _iso(s)
        t0 = np.datetime64(a, "s") - np.timedelta64(_offset_seconds(oa), "s")
        w["t0"] = int(t0.astype(np.int64))
        if w.get("HKTimeZone"):
            day = t0.astype("datetime64[D]").astype(object).toordinal()
            hk.tz_tags[day][w["HKTimeZone"]] += 1
    hk.workouts.append(w)


def _finish_userdata(hk, offsets):
    u = hk.userdata
    if offsets:
        off = offsets.most_common(1)[0][0]
        u["export_offset"] = off
        u["export_offset_min"] = _offset_seconds(off) // 60
        if len(offsets) > 1:
            hk.warnings.append(f"several UTC offsets in timestamps: {dict(offsets)}")
    if u.get("export_date"):
        try:
            t = dt.datetime.strptime(u["export_date"], TIME_FORMAT)
            u["export_offset_min"] = int(t.utcoffset().total_seconds() // 60)
            u["export_day_utc"] = t.astimezone(dt.timezone.utc).date().isoformat()
        except ValueError:
            pass
    for track, name in (("height", "height_cm"), ("weight", "weight_kg")):
        r = hk.records[track]
        if len(r["t0"]):
            i = int(np.argmax(r["t0"]))
            u[name] = round(float(r["value"][i]), 1)
            u[name + "_date"] = str(np.datetime64(int(r["t0"][i]), "s").astype("datetime64[D]"))
        else:
            u[name] = None


# ----------------------------------------------------------------------------
# Device classification: every source -> (class, device file name)
# ----------------------------------------------------------------------------

CLASSES = ("mobile", "wearable", "mobapp")

# Mobile apps (go to "mobapp" whatever device model they stamp on records)
KNOWN_APPS = {
    "sleep++": "Sleep++", "pillow": "Pillow", "sleep cycle": "Sleep_Cycle", "sleepscore": "SleepScore",
    "clock": "Clock", "uhr": "Clock", "reloj": "Clock", "horloge": "Clock", "часы": "Clock",
    "healarium": "Healarium", "welltory": "Welltory", "nike run club": "Nike_Run_Club",
    "fitnessonline": "FitnessOnline", "simple": "Simple",
    "health": "Health", "salud": "Health", "santé": "Health", "здоровье": "Health", "gesundheit": "Health",
}

# Importers that copy records of other devices: records with a device model follow it,
# records without one go to "mobapp"
KNOWN_IMPORTERS = {"health import": "Health_Import"}

# Wearable vendors that write without a device model
KNOWN_WEARABLES = {
    "oura": "Oura", "whoop": "WHOOP", "basis peak": "Basis_Peak", "withings": "Withings",
    "mi fit": "Zepp", "zepp life": "Zepp", "zepp": "Zepp", "mi band": "Zepp", "amazfit": "Zepp",
    "huawei": "Huawei", "fitbit": "Fitbit", "garmin": "Garmin", "polar": "Polar", "suunto": "Suunto",
    "samsung": "Samsung",
}


def _app_name(source):
    s = source.strip().lower()
    if s in KNOWN_APPS:
        return KNOWN_APPS[s]
    head = s.split(":")[0].strip()          # "Simple: Intermittent Fasting"
    return KNOWN_APPS.get(head)


def _vendor(text):
    t = text.lower()
    for k, v in KNOWN_WEARABLES.items():
        if k in t:
            return v
    return None


def _safe_name(s):
    s = re.sub(r"[^\w+]+", "_", s, flags=re.UNICODE).strip("_")
    return s or "unknown"


def classify_sources(sources, device_map=None):
    """
    Assign each source entry a device class and a device file name.

    Rules, first match wins (PLAN §3c):

    1. ``device_map`` override: source name -> class, or -> (class, device name)
    2. known mobile app -> mobapp
    3. device model iPhone -> mobile; Watch -> wearable; Withings/other vendor model -> wearable
    4. known wearable vendor in the device name (e.g. "MI Band 2" written by an iPhone app) -> wearable
    5. importer (``Health Import``) without a model -> mobapp
    6. no model, but the same source name has exactly one model class elsewhere -> that class
       (iPhone sleep schedule, watch resting HR)
    7. known wearable vendor in the source name -> wearable
    8. source name contains "iPhone" -> mobile; "Watch" -> wearable
    9. anything else -> mobapp

    Adds keys ``cls``, ``dev`` and ``rule`` to each entry (in place) and returns the list.
    """
    device_map = device_map or {}
    by_name = defaultdict(set)
    for s in sources:
        c = _model_class(s)
        if c is not None:
            by_name[s["source"]].add(c)
    for s in sources:
        name, model = s["source"], s["model"]
        if name in device_map:
            v = device_map[name]
            cls, dev = (v, _safe_name(name)) if isinstance(v, str) else tuple(v)
            s.update(cls=cls, dev=dev, rule="device_map")
            continue
        app = _app_name(name)
        if app is not None:
            s.update(cls="mobapp", dev=app, rule="app")
            continue
        c = _model_class(s)
        if c is not None:
            s.update(cls=c[0], dev=c[1], rule="model")
            continue
        v = _vendor(s["device"] + " " + s["manufacturer"])
        if v is not None:
            s.update(cls="wearable", dev=v, rule="vendor")
            continue
        imp = KNOWN_IMPORTERS.get(name.strip().lower())
        if imp is not None:
            s.update(cls="mobapp", dev=imp, rule="importer")
            continue
        if len(by_name[name]) == 1:
            c = next(iter(by_name[name]))
            s.update(cls=c[0], dev=c[1], rule="same_name")
            continue
        v = _vendor(name)
        if v is not None:
            s.update(cls="wearable", dev=v, rule="vendor")
            continue
        low = name.lower()
        if "iphone" in low:
            s.update(cls="mobile", dev="iPhone", rule="name")
        elif "watch" in low:
            s.update(cls="wearable", dev="Apple_Watch", rule="name")
        else:
            s.update(cls="mobapp", dev=_safe_name(name), rule="unknown")
    return sources


def _model_class(s):
    model = (s.get("model") or "").lower()
    if not model:
        return None
    if model.startswith("iphone"):
        return ("mobile", "iPhone")
    if model.startswith("watch"):
        return ("wearable", "Apple_Watch")
    v = _vendor(model + " " + s.get("manufacturer", "") + " " + s.get("device", ""))
    if v is not None:
        return ("wearable", v)
    return None


# ----------------------------------------------------------------------------
# Export -> npz files
# ----------------------------------------------------------------------------

MINUTE_TRACKS = ("steps", "sleep", "bpm")
DAILY_TRACKS = ("weight", "rhr", "hrv")
GROUPS = ("all", "mobile", "wearable", "mobapp")


def build_arrays(hk, device_map=None, tz_file=None, tz_file_override=False):
    """
    Turn a parsed export into npz-ready dicts, one per group and per device.

    Returns
    -------
    (generator, dict)
        Generator of ``(name, data)`` with name in ``all, mobile, wearable, mobapp, <Device>``
        (built lazily, one at a time, to keep memory low), and an info dict for ``run.json``.
    """
    from mhealthdata import grid, tz as tzm

    classify_sources(hk.sources, device_map)
    info = {"warnings": list(hk.warnings)}
    t0 = [hk.records[k]["t0"] for k in MINUTE_TRACKS if len(hk.records[k]["t0"])]
    t1 = [hk.records[k]["t1"] for k in MINUTE_TRACKS if len(hk.records[k]["t1"])]
    if not t0:
        raise ValueError("No steps, sleep or heart-rate records in this export.")
    first = int(grid.seconds_to_ordinal(min(int(a.min()) for a in t0)))
    last = int(grid.seconds_to_ordinal(max(int(a.max()) for a in t1)))
    idate = grid.make_idate(first, last)
    info["first_day"] = dt.date.fromordinal(first).isoformat()
    info["last_day"] = dt.date.fromordinal(last).isoformat()
    info["n_days"] = len(idate)

    # time zone: observations only, best first
    tz, tz_src = tzm.empty_tz(len(idate))
    tzm.set_evidence(tz, tz_src, idate, tzm.offsets_from_zone_counts(hk.tz_tags), "tag")
    gps_days = {}
    for w in hk.workouts:
        r = w.get("_route")
        if r and r.get("tz") and "t0" in w:
            day = int(grid.seconds_to_ordinal(w["t0"]))
            gps_days.setdefault(day, tzm.zone_offset(r["tz"], day))
    tzm.set_evidence(tz, tz_src, idate, gps_days, "gps")
    u = hk.userdata
    if u.get("export_day_utc") and u.get("export_offset_min") is not None:
        day = dt.date.fromisoformat(u["export_day_utc"]).toordinal()
        tzm.set_evidence(tz, tz_src, idate, {day: u["export_offset_min"]}, "export")
    if tz_file is not None:
        tzm.set_evidence(tz, tz_src, idate, tzm.load_tz_file(tz_file, idate), "file", override=tz_file_override)
    unknown = sorted({z for c in hk.tz_tags.values() for z in c if tzm.zone(z) is None})
    if unknown:
        info["warnings"].append(f"unknown HKTimeZone names ignored: {unknown}")
    info["tz_days_by_source"] = {k: int((tz_src == v).sum()) for k, v in tzm.TZ_SRC.items()}
    info["_tz"] = (idate, tz.copy(), tz_src.copy())

    long_records = {k: int(((hk.records[k]["t1"] - hk.records[k]["t0"]) > 86400).sum()) for k in MINUTE_TRACKS}
    long_records = {k: v for k, v in long_records.items() if v}
    if long_records:
        info["warnings"].append(f"records longer than 24 h cut to 24 h: {long_records}")

    cls = np.array([s["cls"] for s in hk.sources] or [""], dtype=object)
    dev = np.array([s["dev"] for s in hk.sources] or [""], dtype=object)
    selections = {"all": np.ones(len(cls), bool)}
    for g in GROUPS[1:]:
        selections[g] = cls == g
    for d in sorted(set(dev) - {""}):
        if d in selections:
            d2 = d + "_device"
            info["warnings"].append(f"device {d} renamed {d2} (clashes with a group name)")
        else:
            d2 = d
        selections[d2] = dev == d

    common = {
        "idate": idate,
        "tz": tz,
        "tz_src": tz_src,
        "platform": np.str_("healthkit"),
        "dob": np.str_(u.get("dob") or ""),
        "sex": np.str_(u.get("sex") or ""),
        "height_cm": np.float32(u["height_cm"]) if u.get("height_cm") else np.float32(np.nan),
    }
    return _iter_arrays(hk, selections, common, idate), info


def _iter_arrays(hk, selections, common, idate):
    from mhealthdata import grid
    for name, sel in selections.items():
        data = dict(common)
        data["device"] = np.str_(name)
        has = False
        for k in MINUTE_TRACKS:
            r = hk.records[k]
            m = sel[r["src"]] if len(r["src"]) else np.zeros(0, bool)
            x = grid.render(k, r["t0"][m], r["t1"][m], r["value"][m], r["src"][m], idate)
            data[k] = grid.to_uint8(x)
            data[k + "_clock"] = np.str_("UTC")
            has |= bool(m.any())
        for k in DAILY_TRACKS:
            r = hk.records[k]
            m = sel[r["src"]] if len(r["src"]) else np.zeros(0, bool)
            data[k] = grid.to_uint8(grid.daily(r["t0"][m], r["value"][m], idate))
            has |= bool(m.any())
        if has or name in GROUPS:
            yield name, data


def process(path, out_dir, user=None, localize=False, tz_file=None, tz_file_override=False,
            device_map=None, progress=False):
    """
    HealthKit export -> ``out_dir/<files>``.

    Writes ``all.npz mobile.npz wearable.npz mobapp.npz <Device>.npz``,
    ``userdata.json``, ``weight.csv``, ``workouts.csv``, ``locations.csv`` and ``run.json``.

    Parameters
    ----------
    path : str
        Export zip, or a folder holding one.
    out_dir : str
        Output folder (created if needed).
    user : str, optional
        User name for ``userdata.json``; default: the input folder name.
    localize : bool, default False
        Put every track on local time (``-l``), guessing unknown days from the nearest observed day.
    tz_file : str, optional
        ``motionscope_locations_v1`` time-zone file.
    device_map : dict or str, optional
        Source name -> class (or [class, device]); dict or path to a JSON file.

    Returns
    -------
    dict
        Contents of ``run.json``.
    """
    import json
    import time
    import resource
    import mhealthdata
    from mhealthdata import tz as tzm

    tstart = time.time()
    path = os.path.expanduser(str(path))
    out_dir = os.path.expanduser(str(out_dir))
    if isinstance(device_map, str):
        with open(os.path.expanduser(device_map), encoding="utf-8") as f:
            device_map = json.load(f)
    if user is None:
        p = path.rstrip("/")
        user = os.path.basename(os.path.dirname(p) if os.path.isfile(p) else p)

    hk = parse_export(path, progress=progress)
    n_routes = read_routes(path, hk)
    t_parse = time.time() - tstart
    arrays, info = build_arrays(hk, device_map, tz_file, tz_file_override)
    idate, tz0, tz_src0 = info.pop("_tz")
    os.makedirs(out_dir, exist_ok=True)
    files = []
    tz_after = None
    for name, data in arrays:
        if localize:
            data = tzm.localize(data)
            if name == "all":
                tz_after = {k: int((data["tz_src"] == v).sum()) for k, v in tzm.TZ_SRC.items()}
        fname = name + ".npz"
        np.savez_compressed(os.path.join(out_dir, fname), **data)
        files.append(fname)
        del data

    # user data and sources
    u = dict(hk.userdata, user=user)
    u["sources"] = [{k: s[k] for k in ("source", "device", "manufacturer", "model", "cls", "dev", "rule", "n")}
                    for s in sorted(hk.sources, key=lambda s: -sum(s["n"].values()))]
    with open(os.path.join(out_dir, "userdata.json"), "w", encoding="utf-8") as f:
        json.dump(u, f, indent=1, ensure_ascii=False)

    # full weight history (UTC dates), whatever the grid
    w = hk.records["weight"]
    order = np.argsort(w["t0"], kind="stable")
    with open(os.path.join(out_dir, "weight.csv"), "w", encoding="utf-8") as f:
        f.write("time_utc,weight_kg,source,class\n")
        for i in order:
            s = hk.sources[w["src"][i]]
            t = str(np.datetime64(int(w["t0"][i]), "s"))
            f.write(f'{t},{w["value"][i]:.2f},"{s["source"]}",{s["cls"]}\n')
    # workouts and places, on the same tz as the npz files
    tz1, tz_src1 = (tz0, tz_src0)
    if localize:
        if tz_file is not None:
            tzm.set_evidence(tz1, tz_src1, idate, tzm.load_tz_file(tz_file, idate), "file",
                             override=tz_file_override)
        tz1, tz_src1 = tzm.fill_nearest(tz1, tz_src1)
    write_csv(os.path.join(out_dir, "workouts.csv"), workout_rows(hk, idate, tz1, tz_src1), WORKOUT_COLUMNS)
    place = day_places(hk, idate, tz1, tz_src1, tz_file)
    write_csv(os.path.join(out_dir, "locations.csv"),
              location_rows(idate, tz1, tz_src1, place, guess=localize), LOCATION_COLUMNS)
    files += ["userdata.json", "weight.csv", "workouts.csv", "locations.csv", "run.json"]

    run = {
        "mhealthdata": mhealthdata.__version__,
        "platform": "healthkit",
        "input": os.path.abspath(path),
        "user": user,
        "localized": bool(localize),
        "tz_file": tz_file,
        "records": {k: int(len(v["t0"])) for k, v in hk.records.items()},
        "workouts": len(hk.workouts),
        "workout_routes": n_routes,
        "gps_lookup": __import__("mhealthdata.places", fromlist=["x"]).gps_available(),
        "seconds_parse": round(t_parse, 1),
        "seconds_total": round(time.time() - tstart, 1),
        "peak_rss_mb_process": _peak_rss_mb(),
        "files": files,
    }
    run.update(info)
    if localize:
        run["tz_days_by_source_after_localize"] = tz_after
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1, ensure_ascii=False)
    return run


def _peak_rss_mb():
    """Peak resident memory of this process so far (MB)."""
    import sys
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 2 ** 20 if sys.platform == "darwin" else r / 2 ** 10)


# ----------------------------------------------------------------------------
# Workouts, routes and per-day places (PLAN §3f)
# ----------------------------------------------------------------------------

def read_routes(path, hk):
    """
    Summarise the GPX route of every workout that has one (in place: ``w["_route"]``).

    Keeps only the median point (in memory), its zone and its country/city;
    coordinates are never written out.
    """
    from mhealthdata import places
    todo = [w for w in hk.workouts if w.get("route_file")]
    if not todo:
        return 0
    zf, member = find_export_xml(path)
    prefix = member.rsplit("/", 1)[0] if "/" in member else ""
    try:
        if zf is not None:
            names = {n.lower(): n for n in zf.namelist()}
        for w in todo:
            rel = w["route_file"].lstrip("/")
            try:
                if zf is not None:
                    name = names.get(f"{prefix}/{rel}".lower().lstrip("/"))
                    if name is None:
                        continue
                    with zf.open(name) as fh:
                        r = places.gpx_summary(fh)
                else:
                    with open(os.path.join(prefix, rel), "rb") as fh:
                        r = places.gpx_summary(fh)
            except (OSError, KeyError, etree.XMLSyntaxError):
                continue
            if r is not None:
                r["tz"] = places.gps_zone(r["lat"], r["lon"])
                w["_route"] = r
    finally:
        if zf is not None:
            zf.close()
    done = [w["_route"] for w in todo if w.get("_route")]
    for r, (cc, city) in zip(done, places.gps_places([(r["lat"], r["lon"]) for r in done])):
        r["country"], r["city"] = cc, city
    return len(done)


def day_places(hk, idate, tz, tz_src, tz_file=None):
    """
    Per-day place: {row: (tz_name, country, city, source)} from the observed evidence.
    Priority: user file > GPS > HKTimeZone tag.
    """
    from mhealthdata import places, tz as tzm
    i0, n = int(idate[0]), len(idate)
    out = {}
    for day, cnt in hk.tz_tags.items():
        if 0 <= day - i0 < n:
            name = next((z for z, _ in cnt.most_common() if tzm.zone(z) is not None), None)
            if name:
                cc, city = places.zone_place(name)
                out[day - i0] = (name, cc, city, "tag")
    for w in hk.workouts:
        r = w.get("_route")
        if r and "t0" in w:
            i = int(_ordinal(w["t0"])) - i0
            if 0 <= i < n:
                zc, zcity = places.zone_place(r.get("tz"))
                out[i] = (r.get("tz"), r.get("country") or zc, r.get("city") or zcity, "gps")
    if tz_file is not None:
        for day, e in tzm.tz_file_days(tz_file, idate).items():
            zc, zcity = places.zone_place(e["tz"])
            out[day - i0] = (e["tz"], e.get("country") or zc, e.get("city") or zcity, "file")
    return out


def _ordinal(t):
    return t // 86400 + 719163


def _num(s):
    try:
        return float(str(s).split()[0])
    except (TypeError, ValueError, IndexError):
        return None


def _conv(value, unit, table):
    v = _num(value)
    if v is None:
        return None
    if unit is None and isinstance(value, str) and " " in value.strip():
        unit = value.split()[1]
    f = table.get(unit)
    return None if f is None else v * f


_DIST = {"m": 1.0, "km": 1000.0, "mi": 1609.344, "yd": 0.9144, "ft": 0.3048, "cm": 0.01}
_ENERGY = {"kcal": 1.0, "Cal": 1.0, "cal": 0.001, "kJ": 1 / 4.184, "J": 1 / 4184}
_TIME = {"min": 1.0, "s": 1 / 60, "h": 60.0, "ms": 1 / 60000}
_LEN = {"cm": 0.01, "m": 1.0, "ft": 0.3048, "in": 0.0254, "km": 1000.0}


def _temperature_c(s):
    v = _num(s)
    if v is None:
        return None
    return round((v - 32) * 5 / 9, 1) if "degF" in str(s) else round(v, 1)


def workout_rows(hk, idate, tz, tz_src):
    """One dict per workout for ``workouts.csv`` (no coordinates)."""
    from mhealthdata import tz as tzm
    names = {v: k for k, v in tzm.TZ_SRC.items()}
    i0 = int(idate[0])
    srcs = [{"source": w.get("sourceName", ""), **{k: v for k, v in
             zip(("device", "manufacturer", "model"),
                 (_device_fields(w.get("device")).get(k, "") for k in ("name", "manufacturer", "model")))}}
            for w in hk.workouts]
    classify_sources(hk.sources + srcs)
    rows = []
    for w, s in zip(hk.workouts, srcs):
        if "t0" not in w:
            continue
        t0 = w["t0"]
        a, oa = _iso(w["endDate"])
        t1 = int((np.datetime64(a, "s") - np.timedelta64(_offset_seconds(oa), "s")).astype(np.int64))
        r = w.get("_route") or {}
        off, how = None, None
        if w.get("HKTimeZone") and tzm.zone(w["HKTimeZone"]) is not None:
            off = int(dt.datetime.fromtimestamp(t0, tzm.zone(w["HKTimeZone"])).utcoffset().total_seconds() // 60)
            how, zname = "tag", w["HKTimeZone"]
        elif r.get("tz") and tzm.zone(r["tz"]) is not None:
            off = int(dt.datetime.fromtimestamp(t0, tzm.zone(r["tz"])).utcoffset().total_seconds() // 60)
            how, zname = "gps", r["tz"]
        else:
            zname = None
            i = int(_ordinal(t0)) - i0
            if 0 <= i < len(tz) and not np.isnan(tz[i]):
                off, how = int(tz[i]), names[int(tz_src[i])]

        def stat(ty, k):
            return w.get(f"stat_{ty}_{k}"), w.get(f"stat_{ty}_unit")

        dist = _conv(w.get("totalDistance"), w.get("totalDistanceUnit"), _DIST)
        if dist is None:
            for ty in ("DistanceWalkingRunning", "DistanceCycling", "DistanceSwimming",
                       "DistanceDownhillSnowSports", "DistanceWheelchair"):
                dist = _conv(*stat(ty, "sum"), _DIST)
                if dist is not None:
                    break
        kcal = _conv(w.get("totalEnergyBurned"), w.get("totalEnergyBurnedUnit"), _ENERGY)
        if kcal is None:
            kcal = _conv(*stat("ActiveEnergyBurned", "sum"), _ENERGY)
        hum = _num(w.get("HKWeatherHumidity"))
        fmt = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        rows.append({
            "start_utc": fmt(t0),
            "end_utc": fmt(t1),
            "start_local": fmt(t0 + off * 60) if off is not None else "",
            "end_local": fmt(t1 + off * 60) if off is not None else "",
            "tz_offset_min": off if off is not None else "",
            "tz_src": how or "",
            "tz_name": zname or "",
            "type": (w.get("workoutActivityType") or "").replace("HKWorkoutActivityType", ""),
            "duration_min": _r(_conv(w.get("duration"), w.get("durationUnit"), _TIME), 2),
            "distance_m": _r(dist, 1),
            "calories_kcal": _r(kcal, 1),
            "altitude_gain_m": _r(_conv(w.get("HKElevationAscended"), None, _LEN), 1),
            "avg_hr": _r(_num(w.get("stat_HeartRate_average")), 1),
            "max_hr": _r(_num(w.get("stat_HeartRate_maximum")), 1),
            "indoor": {"1": "yes", "0": "no"}.get(w.get("HKIndoorWorkout"), ""),
            "temperature_c": _r(_temperature_c(w.get("HKWeatherTemperature")), 1),
            "humidity_pct": _r(hum / 100 if hum is not None and hum > 100 else hum, 1),
            "source": s["source"],
            "device_class": s["cls"],
            "has_route": "yes" if r else "no",
            "country": r.get("country") or "",
            "city": r.get("city") or "",
        })
    rows.sort(key=lambda x: x["start_utc"])
    return rows


def _r(v, nd):
    return "" if v is None else round(v, nd)


def write_csv(fname, rows, columns):
    import csv
    with open(fname, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)


WORKOUT_COLUMNS = ["start_utc", "end_utc", "start_local", "end_local", "tz_offset_min", "tz_src", "tz_name",
                   "type", "duration_min", "distance_m", "calories_kcal", "altitude_gain_m", "avg_hr", "max_hr",
                   "indoor", "temperature_c", "humidity_pct", "source", "device_class", "has_route",
                   "country", "city"]
LOCATION_COLUMNS = ["date", "tz_offset_min", "tz_src", "tz_name", "country", "city", "place_src"]


def location_rows(idate, tz, tz_src, place, guess=False):
    """
    One row per grid day. ``place`` from :func:`day_places`. With ``guess``, days without a
    place copy the nearest observed one and get ``place_src = guessed``.
    """
    from mhealthdata import tz as tzm
    names = {v: k for k, v in tzm.TZ_SRC.items()}
    n = len(idate)
    near = None
    if guess and place:
        known = np.zeros(n, bool)
        known[list(place)] = True
        near = tzm.nearest_known(known)
    rows = []
    for i in range(n):
        p, ps = place.get(i), None
        if p is not None:
            ps = p[3]
        elif near is not None:
            p, ps = place[int(near[i])], "guessed"
        rows.append({
            "date": dt.date.fromordinal(int(idate[i])).isoformat(),
            "tz_offset_min": "" if np.isnan(tz[i]) else int(tz[i]),
            "tz_src": names[int(tz_src[i])],
            "tz_name": p[0] if p else "",
            "country": (p[1] or "") if p else "",
            "city": (p[2] or "") if p else "",
            "place_src": ps or "",
        })
    return rows
