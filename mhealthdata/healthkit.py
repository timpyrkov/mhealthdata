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

# Sleep values -> stage codes (0 none, 1 awake, 2 in bed, 3 rem, 5 light, 6 asleep, 7 deep)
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
        """Start an empty export."""
        self.records = {}
        self.sources = []
        self.tz_tags = defaultdict(Counter)
        self.workouts = []
        self.userdata = {}
        self.warnings = []
        # platform-neutral fields, see mhealthdata.export
        self.platform = "healthkit"
        self.clocks = {}
        self.tz_evidence = []
        self.run_info = {}
        self.workout_rows = None
        self.day_places = None


def find_export_xml(path):
    """
    Locate ``export.xml`` inside a zip, a folder holding a zip, or an extracted folder.


    Parameters
    ----------
    path : str
        Zip, a folder holding one zip, or a folder that already contains ``export.xml``.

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
    """True when this zip member is the export xml."""
    name = _member_name(name).lower()
    return name.endswith(".xml") and not name.endswith("_cda.xml") and not name.startswith(".")


def _xml_candidates(names):
    """Member names that may be ``export.xml``."""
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
        """Start an empty column buffer."""
        self.t0, self.t1, self.off, self.value, self.src = [], [], [], [], []
        self.chunks = []

    def add(self, t0, t1, off, value, src):
        """Append one sample to the buffer."""
        self.t0.append(t0)
        self.t1.append(t1)
        self.off.append(off)
        self.value.append(value)
        self.src.append(src)
        if len(self.t0) >= self.CHUNK:
            self.flush()

    def flush(self):
        """Turn the buffer into numpy columns and clear it."""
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
        """Columns collected so far."""
        self.flush()
        if not self.chunks:
            return dict(t0=np.zeros(0, np.int64), t1=np.zeros(0, np.int64),
                        value=np.zeros(0, np.float32), src=np.zeros(0, np.int32))
        return {k: np.concatenate([c[k] for c in self.chunks]) for k in self.chunks[0]}


def _iso(s):
    """'2024-04-11 05:26:00 +0200' -> ('2024-04-11T05:26:00', '+0200')"""
    return s[:10] + "T" + s[11:19], s[20:25]


def _unit_factor(track, unit):
    """Scale a HealthKit unit onto the unit stored for this track."""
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
        """File object that advances the progress bar as it is read."""
        class R:
            """File wrapper that reports how many bytes were read."""

            def read(self, n=-1):
                """Read bytes and add their length to the progress bar."""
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
    """One Record element into the column buffer."""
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
    """One Workout element onto the export."""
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
    """Profile fields and the export's own offset."""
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
    """App name from a HealthKit source string."""
    s = source.strip().lower()
    if s in KNOWN_APPS:
        return KNOWN_APPS[s]
    head = s.split(":")[0].strip()          # "Simple: Intermittent Fasting"
    return KNOWN_APPS.get(head)


def _vendor(text):
    """Manufacturer from a device string."""
    t = text.lower()
    for k, v in KNOWN_WEARABLES.items():
        if k in t:
            return v
    return None


def _safe_name(s):
    """Device label safe to use as a file name."""
    s = re.sub(r"[^\w+]+", "_", s, flags=re.UNICODE).strip("_")
    return s or "unknown"


def classify_sources(sources, device_map=None):
    """
    Assign each source entry a device class and a device file name.

    Rules, first match wins:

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

    Parameters
    ----------
    sources : list of dict
        Source entries. ``cls`` and ``dev`` are written in place.
    device_map : dict or str, optional
        Source name to class, or ``[class, device]``. A dict or a JSON file.

    Returns
    -------
    None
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
            s.update(cls=str(cls).lower(), dev=dev, rule="device_map")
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
    """Device model to ``mobile``, ``wearable``, or ``mobapp``."""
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

def process(path, out_dir, user=None, localize=False, tz_file=None, device_map=None, progress=False):
    """
    HealthKit export -> ``out_dir/<files>``.

    Writes one ``.npz`` per group and device. Nothing else is written.

    Parameters
    ----------
    path : str
        Export zip, or a folder holding one.
    out_dir : str
        Output folder (created if needed).
    user : str, optional
        User name stored in the returned summary; default: the input folder name.
    localize : bool, default False
        Put every track on local time (``-l``), guessing unknown days from the nearest observed day.
    tz_file : str, optional
        ``motionscope_locations_v1`` time-zone file. On the days it covers, its offset
        replaces whatever the export observed.
    device_map : dict or str, optional
        Source name -> class (or [class, device]); dict or path to a JSON file.

    Returns
    -------
    dict
        A summary of the run (not written to disk).
    """
    from mhealthdata.parsers import HealthkitLoader
    wd = HealthkitLoader(path, progress=progress, device_map=device_map)
    return wd.save(out_dir, user=user, localize=localize, tz_file=tz_file)


def prepare(hk):
    """Fill the platform-neutral fields used by :mod:`mhealthdata.export`.

    Parameters
    ----------
    hk
        Parsed Apple Health export. The fields :mod:`mhealthdata.export` reads are set on it.

    Returns
    -------
    None
    """
    from mhealthdata import grid, tz as tzm
    hk.platform = "healthkit"
    hk.clocks = {"steps": "UTC", "sleep": "UTC", "bpm": "UTC"}
    gps_days = {}
    for w in hk.workouts:
        r = w.get("_route")
        if r and r.get("tz") and "t0" in w:
            day = int(grid.seconds_to_ordinal(w["t0"]))
            gps_days.setdefault(day, tzm.zone_offset(r["tz"], day))
    u = hk.userdata
    export_day = {}
    if u.get("export_day_utc") and u.get("export_offset_min") is not None:
        export_day = {dt.date.fromisoformat(u["export_day_utc"]).toordinal(): u["export_offset_min"]}
    hk.tz_evidence = [("tag", tzm.offsets_from_zone_counts(hk.tz_tags)), ("gps", gps_days), ("export", export_day)]
    unknown = sorted({z for c in hk.tz_tags.values() for z in c if tzm.zone(z) is None})
    if unknown:
        hk.warnings.append(f"unknown HKTimeZone names ignored: {unknown}")
    hk.workout_rows = lambda idate, tz, tz_src: workout_rows(hk, idate, tz, tz_src)
    hk.day_places = lambda idate, tz, tz_src, tz_file: day_places(hk, idate, tz, tz_src, tz_file)


# ----------------------------------------------------------------------------
# Workouts, routes and per-day places
# ----------------------------------------------------------------------------

def read_routes(path, hk):
    """
    Summarise the GPX route of every workout that has one (in place: ``w["_route"]``).

    Keeps only the median point (in memory), its zone and its country/city;
    coordinates are never written out.

    Parameters
    ----------
    path : str
        The same zip or folder passed to :func:`parse_export`.
    hk
        Parsed export. Each workout with a route gains a ``_route`` summary.

    Returns
    -------
    int
        How many routes were read.
    """
    from mhealthdata import parsers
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
                        r = parsers.gpx_summary(fh)
                else:
                    with open(os.path.join(prefix, rel), "rb") as fh:
                        r = parsers.gpx_summary(fh)
            except (OSError, KeyError, etree.XMLSyntaxError):
                continue
            if r is not None:
                r["tz"] = parsers.gps_zone(r["lat"], r["lon"])
                w["_route"] = r
    finally:
        if zf is not None:
            zf.close()
    done = [w["_route"] for w in todo if w.get("_route")]
    for r, (cc, city) in zip(done, parsers.gps_places([(r["lat"], r["lon"]) for r in done])):
        r["country"], r["city"] = cc, city
    return len(done)


def day_places(hk, idate, tz, tz_src, tz_file=None):
    """
    Per-day place: {row: (tz_name, country, city, source)} from the observed evidence.
    Priority: user file > GPS > HKTimeZone tag.

    Parameters
    ----------
    hk
        Parsed export, including route summaries.
    idate : ndarray
        Day ordinals.
    tz, tz_src : ndarray
        Daily offset and its source. Used to know which days already have a zone.
    tz_file : str, optional
        ``motionscope_locations_v1`` file. Its days win.

    Returns
    -------
    dict
        Row index to ``(zone name, country, city, source)``.
    """
    from mhealthdata import parsers, tz as tzm
    i0, n = int(idate[0]), len(idate)
    out = {}
    for day, cnt in hk.tz_tags.items():
        if 0 <= day - i0 < n:
            name = next((z for z, _ in cnt.most_common() if tzm.zone(z) is not None), None)
            if name:
                cc, city = parsers.zone_place(name)
                out[day - i0] = (name, cc, city, "tag")
    for w in hk.workouts:
        r = w.get("_route")
        if r and r.get("tz") and "t0" in w:      # no zone without the [geo] extra
            i = int(_ordinal(w["t0"])) - i0
            if 0 <= i < n:
                zc, zcity = parsers.zone_place(r.get("tz"))
                out[i] = (r.get("tz"), r.get("country") or zc, r.get("city") or zcity, "gps")
    if tz_file is not None:
        for day, e in tzm.tz_file_days(tz_file, idate).items():
            zc, zcity = parsers.zone_place(e["tz"])
            out[day - i0] = (e["tz"], e.get("country") or zc, e.get("city") or zcity, "file")
    return out


def _ordinal(t):
    """Seconds to a day ordinal."""
    return t // 86400 + 719163


def _num(s):
    """A float, or None when the text is empty or not a number."""
    try:
        return float(str(s).split()[0])
    except (TypeError, ValueError, IndexError):
        return None


def _conv(value, unit, table):
    """Convert ``value`` with ``table``, leaving it unchanged when the unit is unknown."""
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
    """Temperature text to degrees Celsius."""
    v = _num(s)
    if v is None:
        return None
    return round((v - 32) * 5 / 9, 1) if "degF" in str(s) else round(v, 1)


def workout_rows(hk, idate, tz, tz_src):
    """One dict per workout. Coordinates are not copied onto the dict.

    Parameters
    ----------
    hk
        Parsed export.
    idate, tz, tz_src : ndarray
        Day grid and the daily offset.

    Returns
    -------
    list of dict
        One dict per workout. Coordinates stay off the dict.
    """
    from mhealthdata import tz as tzm
    names = {v: k for k, v in tzm.TZ_SRC.items()}
    i0 = int(idate[0])
    srcs = [{"source": w.get("sourceName", ""), **{k: v for k, v in
             zip(("device", "manufacturer", "model"),
                 (_device_fields(w.get("device")).get(k, "") for k in ("name", "manufacturer", "model")))}}
            for w in hk.workouts]
    classify_sources([dict(s) for s in hk.sources] + srcs, getattr(hk, "device_map", None))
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
            if 0 <= i < len(tz) and tz[i] != tzm.TZ_NONE:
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
            "device": s.get("dev") or "",
            "device_class": s["cls"],
            "has_route": "yes" if r else "no",
            "country": r.get("country") or "",
            "city": r.get("city") or "",
        })
    rows.sort(key=lambda x: x["start_utc"])
    return rows


def _r(v, nd):
    """Rounded float as text, or an empty string when the value is missing."""
    return "" if v is None else round(v, nd)
