"""Tests for the streaming Apple Health pipeline on a tiny synthetic export."""

import json
import zipfile
import datetime as dt
import unicodedata

import numpy as np
import pytest

from mhealthdata import grid, tz as tzm
from mhealthdata.applehealth import parse_export, classify_sources, process
from mhealthdata.__main__ import main

WATCH = "&lt;&lt;HKDevice: 0x1&gt;, name:Apple Watch, manufacturer:Apple Inc., model:Watch, hardware:Watch6,1&gt;"
PHONE = "&lt;&lt;HKDevice: 0x2&gt;, name:iPhone, manufacturer:Apple Inc., model:iPhone, hardware:iPhone12,1&gt;"


def rec(type_, src, start, end, value, device=None, unit="count", tz=None):
    dev = f' device="{device}"' if device else ""
    meta = f'\n  <MetadataEntry key="HKTimeZone" value="{tz}"/>' if tz else ""
    return (f'<Record type="HKQuantityTypeIdentifier{type_}" sourceName="{src}"{dev} unit="{unit}" '
            f'startDate="{start}" endDate="{end}" value="{value}">{meta}\n</Record>')


def sleep(src, start, end, value, tz=None):
    meta = f'\n  <MetadataEntry key="HKTimeZone" value="{tz}"/>' if tz else ""
    return (f'<Record type="HKCategoryTypeIdentifierSleepAnalysis" sourceName="{src}" '
            f'startDate="{start}" endDate="{end}" value="HKCategoryValueSleepAnalysis{value}">{meta}\n</Record>')


RECORDS = [
    # Two days, everything written at the export offset +0200.
    # 2024-04-10: Madrid; 2024-04-11: Ho Chi Minh (+0700)
    rec("StepCount", "User’s iPhone", "2024-04-10 10:00:00 +0200", "2024-04-10 10:10:00 +0200", 100, PHONE),
    rec("StepCount", "User’s Apple Watch", "2024-04-10 10:00:00 +0200", "2024-04-10 10:10:00 +0200", 120, WATCH),
    rec("HeartRate", "User’s Apple Watch", "2024-04-10 10:05:00 +0200", "2024-04-10 10:05:00 +0200", 80, WATCH, "count/min"),
    rec("HeartRate", "User’s Apple Watch", "2024-04-10 10:05:30 +0200", "2024-04-10 10:05:30 +0200", 90, WATCH, "count/min"),
    rec("HeartRate", "Health Import", "2024-04-10 11:00:00 +0200", "2024-04-10 11:00:00 +0200", 70, WATCH, "count/min"),
    rec("HeartRate", "Health Import", "2024-04-10 12:00:00 +0200", "2024-04-10 12:00:00 +0200", 60, None, "count/min"),
    # night 1 in Madrid: in bed 23:00-07:00 local (21:00-05:00 UTC), deep sleep 01:00-02:00 local
    sleep("User’s Apple Watch", "2024-04-09 23:00:00 +0200", "2024-04-10 07:00:00 +0200", "InBed", tz="Europe/Madrid"),
    sleep("User’s Apple Watch", "2024-04-10 01:00:00 +0200", "2024-04-10 02:00:00 +0200", "AsleepDeep", tz="Europe/Madrid"),
    # night 2 in Vietnam: REM 02:00-03:00 local (+0700) = 19:00-20:00 UTC on 04-11
    sleep("User’s Apple Watch", "2024-04-11 21:00:00 +0200", "2024-04-11 22:00:00 +0200", "AsleepREM", tz="Asia/Ho_Chi_Minh"),
    sleep("Sleep++", "2024-04-11 20:00:00 +0200", "2024-04-11 23:00:00 +0200", "Asleep"),
    rec("BodyMass", "Withings", "2024-04-10 08:00:00 +0200", "2024-04-10 08:00:00 +0200", 154.32, None, "lb"),
    rec("Height", "Health", "2020-01-01 08:00:00 +0200", "2020-01-01 08:00:00 +0200", 1.8, None, "m"),
    rec("ActiveEnergyBurned", "User’s Apple Watch", "2024-04-10 10:00:00 +0200", "2024-04-10 10:10:00 +0200", 5, WATCH, "kcal"),
]


GPX = """<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>
<trkpt lon="106.70" lat="10.77"><time>2024-04-12T23:00:00Z</time></trkpt>
<trkpt lon="106.71" lat="10.78"><time>2024-04-12T23:00:01Z</time></trkpt>
<trkpt lon="106.72" lat="10.79"><time>2024-04-12T23:00:02Z</time></trkpt>
</trkseg></trk></gpx>"""


def make_zip(path, records=RECORDS, xml_name="exportación.xml"):
    xml = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<!DOCTYPE HealthData [<!ELEMENT HealthData (ExportDate,Me,(Record|Workout)*)>]>',
           '<HealthData locale="es_ES">',
           ' <ExportDate value="2024-07-18 16:47:45 +0200"/>',
           ' <Me HKCharacteristicTypeIdentifierDateOfBirth="1980-01-02" '
           'HKCharacteristicTypeIdentifierBiologicalSex="HKBiologicalSexFemale"/>']
    xml += records
    xml += ['<Workout workoutActivityType="HKWorkoutActivityTypeWalking" duration="60" durationUnit="min" '
            'sourceName="User’s Apple Watch" startDate="2024-04-10 18:00:00 +0200" endDate="2024-04-10 19:00:00 +0200">'
            '<MetadataEntry key="HKTimeZone" value="Europe/Madrid"/>'
            '<MetadataEntry key="HKWeatherTemperature" value="68 degF"/>'
            '<MetadataEntry key="HKWeatherHumidity" value="6500 %"/>'
            '<WorkoutStatistics type="HKQuantityTypeIdentifierDistanceWalkingRunning" sum="3.5" unit="km"/>'
            '<WorkoutStatistics type="HKQuantityTypeIdentifierHeartRate" average="101" maximum="130" unit="count/min"/>'
            '</Workout>',
            # older-style workout, two days later, with a GPS route in Ho Chi Minh City, no tag
            '<Workout workoutActivityType="HKWorkoutActivityTypeRunning" duration="1800" durationUnit="s" '
            'totalDistance="5" totalDistanceUnit="km" totalEnergyBurned="300" totalEnergyBurnedUnit="kcal" '
            'sourceName="User’s Apple Watch" startDate="2024-04-13 01:00:00 +0200" endDate="2024-04-13 01:30:00 +0200">'
            '<WorkoutRoute sourceName="User’s Apple Watch"><FileReference path="/workout-routes/route_1.gpx"/>'
            '</WorkoutRoute></Workout>',
            '</HealthData>']
    name = unicodedata.normalize("NFD", xml_name)       # iOS writes the NFD form
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"apple_health_export/{name}", "\n".join(xml))
        zf.writestr("apple_health_export/export_cda.xml", "<cda/>")
        zf.writestr("apple_health_export/workout-routes/route_1.gpx", GPX)
    return path


@pytest.fixture
def export_zip(tmp_path):
    d = tmp_path / "in" / "User"
    d.mkdir(parents=True)
    return make_zip(d / "exportación.zip")


def ordinal(y, m, d):
    return dt.date(y, m, d).toordinal()


def test_parse(export_zip):
    ex = parse_export(export_zip)
    assert ex.userdata["export_xml"] == "exportación.xml"
    assert ex.userdata["dob"] == "1980-01-02" and ex.userdata["sex"] == "female"
    assert ex.userdata["export_offset_min"] == 120
    assert ex.userdata["height_cm"] == pytest.approx(180)
    assert ex.userdata["weight_kg"] == pytest.approx(70.0, abs=0.01)
    n = {k: len(v["t0"]) for k, v in ex.records.items()}
    assert n == {"steps": 2, "bpm": 4, "sleep": 4, "rhr": 0, "hrv": 0, "weight": 1, "height": 1}
    # exact UTC instants
    t0 = ex.records["steps"]["t0"][0]
    assert dt.datetime.fromtimestamp(int(t0), dt.timezone.utc) == dt.datetime(2024, 4, 10, 8, 0, tzinfo=dt.timezone.utc)
    assert sorted(ex.records["sleep"]["value"].tolist()) == [2, 3, 6, 7]
    assert ex.tz_tags[ordinal(2024, 4, 11)]["Asia/Ho_Chi_Minh"] == 1
    assert len(ex.workouts) == 2


def test_classify(export_zip):
    ex = parse_export(export_zip)
    c = {(s["source"], s["model"]): (s["cls"], s["dev"]) for s in classify_sources(ex.sources)}
    assert c[("User’s iPhone", "iPhone")] == ("mobile", "iPhone")
    assert c[("User’s Apple Watch", "Watch")] == ("wearable", "Apple_Watch")
    assert c[("User’s Apple Watch", "")] == ("wearable", "Apple_Watch")      # sleep without model: same name
    assert c[("Health Import", "Watch")] == ("wearable", "Apple_Watch")
    assert c[("Health Import", "")] == ("mobapp", "Health_Import")
    assert c[("Sleep++", "")] == ("mobapp", "Sleep++")
    assert c[("Withings", "")] == ("wearable", "Withings")
    override = classify_sources(ex.sources, {"Sleep++": "wearable"})
    assert [s["cls"] for s in override if s["source"] == "Sleep++"] == ["wearable"]


def test_process(export_zip, tmp_path):
    out = tmp_path / "out"
    run = process(export_zip, out)
    assert run["user"] == "User"
    for g in ("All", "Mobile", "Wearable", "Mobapp", "iPhone", "Apple_Watch", "Sleep++", "Withings"):
        assert (out / f"{g}.npz").exists(), g
    ref = None
    for f in out.glob("*.npz"):
        d = np.load(f)
        assert len(d["idate"]) % 7 == 0
        assert dt.date.fromordinal(int(d["idate"][0])).weekday() == 0   # Monday
        assert dt.date.fromordinal(int(d["idate"][-1])).weekday() == 6  # Sunday
        ref = d["idate"] if ref is None else ref
        assert np.array_equal(ref, d["idate"])
        meta = json.loads(str(d["metadata"]))
        for k in ("steps", "sleep", "bpm"):
            if k in d.files:
                assert meta[k + "_clock"] == "UTC"
        order = ["idate", "steps", "sleep", "bpm", "rhr", "hrv", "weight", "workout", "location",
                 "tz", "tz_src", "metadata"]
        assert list(d.files) == [k for k in order if k in d.files]
    a = np.load(out / "All.npz")
    i = int(np.flatnonzero(a["idate"] == ordinal(2024, 4, 10))[0])
    # steps: max of iPhone (100) and Watch (120), not the sum
    assert a["steps"][i].sum() == 120
    assert np.load(out / "Mobile.npz")["steps"][i].sum() == 100
    # bpm: 80 and 90 in the same minute -> mean 85, at 08:05 UTC
    assert a["bpm"][i, 8 * 60 + 5] == 85
    # sleep: deep wins over in-bed; in bed until 05:00 UTC
    assert a["sleep"][i - 1, 21 * 60] == 2                      # in bed from 21:00 UTC
    assert a["sleep"][i - 1, 23 * 60 + 30] == 7                 # 01:30 local = 23:30 UTC previous day
    assert a["sleep"][i, 30] == 2
    assert a["sleep"][i, 4 * 60 + 59] == 2 and a["sleep"][i, 5 * 60] == 0
    assert a["weight"][i] == 70
    assert a["workout"].dtype == np.int16 and int((a["workout"] >= 0).sum()) == 1
    assert a["location"].dtype.kind == "U"
    assert a["location"][i - 1] == "Europe/Madrid" and a["location"][i] == "Europe/Madrid"
    assert a["location"][i + 1] == "Asia/Ho_Chi_Minh" and a["location"][i + 3] == ""
    # tz: tag on both days, -1 elsewhere
    assert a["tz"].dtype == np.int16
    assert a["tz"][i] == 120 and a["tz_src"][i] == tzm.TZ_SRC["tag"]
    assert a["tz"][i + 1] == 420
    assert a["tz"][i + 3] == tzm.TZ_NONE and a["tz_src"][i + 3] == 0     # 04-12 has the GPS route
    meta = json.loads(str(a["metadata"]))
    assert meta["dob"] == "1980-01-02" and meta["height_cm"] == pytest.approx(180)
    assert {p.suffix for p in out.iterdir()} == {".npz"}


def test_localize(export_zip, tmp_path):
    from mhealthdata import parsers
    utc = tmp_path / "utc"
    loc = tmp_path / "loc"
    process(export_zip, utc)
    run = process(export_zip, loc, localize=True)
    a, b = np.load(utc / "All.npz"), np.load(loc / "All.npz")
    clocks = json.loads(str(b["metadata"]))
    assert all(clocks[k + "_clock"] == "Local" for k in ("steps", "sleep", "bpm"))
    assert not (b["tz"] == tzm.TZ_NONE).any()
    assert b["steps"].sum() == a["steps"].sum()
    i = int(np.flatnonzero(b["idate"] == ordinal(2024, 4, 10))[0])
    assert b["steps"][i, 10 * 60: 10 * 60 + 10].sum() == 120        # 10:00 local Madrid
    assert b["sleep"][i, 1 * 60 + 30] == 7                         # deep sleep 01:30 local
    assert b["sleep"][i + 2, 2 * 60 + 30] == 3                     # REM 19:30 UTC 04-11 = 02:30 local 04-12
    assert b["tz_src"][i - 2] == tzm.TZ_SRC["guessed"] and b["tz"][i - 2] == 120   # 04-09 itself is tagged (in-bed record)
    assert b["tz_src"][i + 4] == tzm.TZ_SRC["guessed"] and b["tz"][i + 4] == 420
    assert run["tz_days_by_source_after_localize"]["guessed"] == len(b["idate"]) - 3 - parsers.gps_available()


def test_fill_nearest_tie_goes_earlier():
    tz = np.array([tzm.TZ_NONE, 60, tzm.TZ_NONE, tzm.TZ_NONE, 180, tzm.TZ_NONE], np.int16)
    src = np.where(tz == tzm.TZ_NONE, 0, 2).astype(np.uint8)
    f, s = tzm.fill_nearest(tz, src)
    assert f.tolist() == [60, 60, 60, 180, 180, 180]
    assert s.tolist() == [7, 2, 7, 7, 2, 7]
    with pytest.raises(ValueError):
        tzm.fill_nearest(np.full(3, tzm.TZ_NONE, np.int16), np.zeros(3, np.uint8))


def test_shift_track_merges_and_skips():
    x = np.zeros((2, 1440), np.uint8)
    x[0, 1439] = 10
    x[1, 0] = 5
    # westward: day 1 at -60 lands its first minute on day 0, 23:00
    out = tzm.shift_track(x, np.array([0, -60]), "steps")
    assert out[0, 1439] == 10 and out[0, 1380] == 5
    out = tzm.shift_track(x, np.array([60, 60]), "steps")
    assert out[1, 59] == 10 and out[1, 60] == 5


def test_tz_file_rules(tmp_path):
    f = tmp_path / "loc.json"
    f.write_text(json.dumps({"format": "motionscope_locations_v1",
        "locations": [{"start": "2024-01-01", "end": "2024-12-31", "tz": "Europe/Moscow"}],
        "travels": [{"start": "2024-03-01", "end": "2024-03-20", "tz": "Europe/Madrid"},
                    {"start": "2024-03-10", "end": "2024-03-12", "tz": "Asia/Tbilisi"}]}))
    idate = grid.make_idate(ordinal(2024, 2, 25), ordinal(2024, 3, 25), margin=0)
    off = tzm.load_tz_file(f, idate)
    assert off[ordinal(2024, 2, 28)] == 180         # Moscow
    assert off[ordinal(2024, 3, 5)] == 60           # Madrid travel (winter)
    assert off[ordinal(2024, 3, 11)] == 240         # shorter Tbilisi travel wins
    assert off[ordinal(2024, 3, 20)] == 60          # last travel day
    assert off[ordinal(2024, 3, 21)] == 180


def test_render_steps_keep_totals():
    idate = grid.make_idate(ordinal(2024, 4, 10), ordinal(2024, 4, 10))
    t0 = np.array([(ordinal(2024, 4, 10) - grid.EPOCH_ORDINAL) * 86400 + 3600])
    x = grid.render("steps", t0, t0 + 7 * 60, np.array([10.0]), np.array([0]), idate)
    assert x.sum() == 10 and x.max() == 2


def test_to_uint_ranges():
    x = [300.4, np.nan, -3, 70000]
    assert grid.to_uint(x).tolist() == [255, 0, 0, 255]
    assert grid.to_uint(x, "uint16").tolist() == [300, 0, 0, 65535]
    assert grid.to_uint(x, np.uint16).dtype == np.uint16
    for bad in ("int16", "float32", "uint32", "nope"):
        with pytest.raises(ValueError):
            grid.to_uint(x, bad)


def test_uint16_keeps_values_above_255(tmp_path):
    from mhealthdata import AppleHealthLoader
    burst = [
        rec("StepCount", "User’s Apple Watch", "2024-04-10 12:00:00 +0200", "2024-04-10 12:01:00 +0200", 600, WATCH),
        rec("BodyMass", "Withings", "2024-04-11 08:00:00 +0200", "2024-04-11 08:00:00 +0200", 661.39, None, "lb"),
    ]
    z = make_zip(tmp_path / "export.zip", RECORDS + burst)
    wd = AppleHealthLoader(z)
    a8, a16 = wd.get_device_data(), wd.get_device_data(dtype="uint16")
    i = int(np.flatnonzero(a8["idate"] == ordinal(2024, 4, 10))[0])
    for k in ("steps", "bpm", "weight"):
        assert a8[k].dtype == np.uint8 and a16[k].dtype == np.uint16, k
    assert a16["sleep"].dtype == np.uint8 and np.array_equal(a8["sleep"], a16["sleep"])
    assert np.array_equal(a8["bpm"], a16["bpm"])                   # below 255: same values
    assert a8["steps"][i, 10 * 60] == 255 and a16["steps"][i, 10 * 60] == 600   # 12:00 +0200 = 10:00 UTC
    assert a8["weight"][i + 1] == 255 and a16["weight"][i + 1] == 300
    loc = wd.get_device_data(localize=True, dtype="uint16")
    assert loc["steps"].dtype == np.uint16 and loc["steps"].max() == 600
    assert loc["weight"].dtype == np.uint16 and loc["weight"].max() == 300
    run = wd.save(tmp_path / "out", dtype="uint16")
    saved = np.load(tmp_path / "out" / "All.npz")
    assert run["dtype"] == "uint16" and saved["steps"].dtype == np.uint16 and saved["weight"].dtype == np.uint16
    assert saved["weight"].max() == 300
    main(["applehealth", str(z), str(tmp_path / "cli"), "-q", "--uint16"])
    b = np.load(tmp_path / "cli" / "All.npz")
    assert b["steps"].dtype == np.uint16 and b["steps"].max() == 600 and b["sleep"].dtype == np.uint8
    assert b["weight"].dtype == np.uint16 and b["weight"].max() == 300
    with pytest.raises(ValueError):
        wd.get_device_data(dtype="int16")


def test_cli_batch(tmp_path):
    root = tmp_path / "HEALTHKIT"
    for u in ("A", "B"):
        (root / u).mkdir(parents=True)
        make_zip(root / u / "export.zip", xml_name="export.xml")
    main(["applehealth", str(root), str(tmp_path / "WORK"), "-q", "-l"])
    for u in ("A", "B"):
        folder = tmp_path / "WORK" / u
        assert {p.suffix for p in folder.iterdir()} == {".npz"}
        clocks = json.loads(str(np.load(folder / "All.npz")["metadata"]))
        assert clocks["steps_clock"] == "Local"


def test_workouts_and_locations(export_zip, tmp_path):
    from mhealthdata import parsers
    out = tmp_path / "out"
    run = process(export_zip, out)
    assert run["workout_routes"] == 1
    assert {p.suffix for p in out.iterdir()} == {".npz"}
    a = np.load(out / "All.npz")
    i = int(np.flatnonzero(a["idate"] == ordinal(2024, 4, 10))[0])
    assert a["location"][i] == "Europe/Madrid"
    assert "106.7" not in a["location"].tolist() and "10.78" not in a["location"].tolist()
    if parsers.gps_available():
        assert a["location"][i + 2] == "Asia/Ho_Chi_Minh"          # GPS route on 04-12
        assert a["tz"][i + 2] == 420 and a["tz_src"][i + 2] == tzm.TZ_SRC["gps"]
