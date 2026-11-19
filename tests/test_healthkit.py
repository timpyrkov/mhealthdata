"""Tests for the streaming HealthKit pipeline on a tiny synthetic export."""

import json
import zipfile
import datetime as dt
import unicodedata

import numpy as np
import pytest

from mhealthdata import grid, tz as tzm
from mhealthdata.healthkit import parse_export, classify_sources, process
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
    rec("StepCount", "Tim’s iPhone", "2024-04-10 10:00:00 +0200", "2024-04-10 10:10:00 +0200", 100, PHONE),
    rec("StepCount", "Tim’s Apple Watch", "2024-04-10 10:00:00 +0200", "2024-04-10 10:10:00 +0200", 120, WATCH),
    rec("HeartRate", "Tim’s Apple Watch", "2024-04-10 10:05:00 +0200", "2024-04-10 10:05:00 +0200", 80, WATCH, "count/min"),
    rec("HeartRate", "Tim’s Apple Watch", "2024-04-10 10:05:30 +0200", "2024-04-10 10:05:30 +0200", 90, WATCH, "count/min"),
    rec("HeartRate", "Health Import", "2024-04-10 11:00:00 +0200", "2024-04-10 11:00:00 +0200", 70, WATCH, "count/min"),
    rec("HeartRate", "Health Import", "2024-04-10 12:00:00 +0200", "2024-04-10 12:00:00 +0200", 60, None, "count/min"),
    # night 1 in Madrid: in bed 23:00-07:00 local (21:00-05:00 UTC), deep sleep 01:00-02:00 local
    sleep("Tim’s Apple Watch", "2024-04-09 23:00:00 +0200", "2024-04-10 07:00:00 +0200", "InBed", tz="Europe/Madrid"),
    sleep("Tim’s Apple Watch", "2024-04-10 01:00:00 +0200", "2024-04-10 02:00:00 +0200", "AsleepDeep", tz="Europe/Madrid"),
    # night 2 in Vietnam: REM 02:00-03:00 local (+0700) = 19:00-20:00 UTC on 04-11
    sleep("Tim’s Apple Watch", "2024-04-11 21:00:00 +0200", "2024-04-11 22:00:00 +0200", "AsleepREM", tz="Asia/Ho_Chi_Minh"),
    sleep("Sleep++", "2024-04-11 20:00:00 +0200", "2024-04-11 23:00:00 +0200", "Asleep"),
    rec("BodyMass", "Withings", "2024-04-10 08:00:00 +0200", "2024-04-10 08:00:00 +0200", 154.32, None, "lb"),
    rec("Height", "Health", "2020-01-01 08:00:00 +0200", "2020-01-01 08:00:00 +0200", 1.8, None, "m"),
    rec("ActiveEnergyBurned", "Tim’s Apple Watch", "2024-04-10 10:00:00 +0200", "2024-04-10 10:10:00 +0200", 5, WATCH, "kcal"),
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
            'sourceName="Tim’s Apple Watch" startDate="2024-04-10 18:00:00 +0200" endDate="2024-04-10 19:00:00 +0200">'
            '<MetadataEntry key="HKTimeZone" value="Europe/Madrid"/>'
            '<MetadataEntry key="HKWeatherTemperature" value="68 degF"/>'
            '<MetadataEntry key="HKWeatherHumidity" value="6500 %"/>'
            '<WorkoutStatistics type="HKQuantityTypeIdentifierDistanceWalkingRunning" sum="3.5" unit="km"/>'
            '<WorkoutStatistics type="HKQuantityTypeIdentifierHeartRate" average="101" maximum="130" unit="count/min"/>'
            '</Workout>',
            # older-style workout, two days later, with a GPS route in Ho Chi Minh City, no tag
            '<Workout workoutActivityType="HKWorkoutActivityTypeRunning" duration="1800" durationUnit="s" '
            'totalDistance="5" totalDistanceUnit="km" totalEnergyBurned="300" totalEnergyBurnedUnit="kcal" '
            'sourceName="Tim’s Apple Watch" startDate="2024-04-13 01:00:00 +0200" endDate="2024-04-13 01:30:00 +0200">'
            '<WorkoutRoute sourceName="Tim’s Apple Watch"><FileReference path="/workout-routes/route_1.gpx"/>'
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
    d = tmp_path / "in" / "Tim"
    d.mkdir(parents=True)
    return make_zip(d / "exportación.zip")


def ordinal(y, m, d):
    return dt.date(y, m, d).toordinal()


def test_parse(export_zip):
    hk = parse_export(export_zip)
    assert hk.userdata["export_xml"] == "exportación.xml"
    assert hk.userdata["dob"] == "1980-01-02" and hk.userdata["sex"] == "female"
    assert hk.userdata["export_offset_min"] == 120
    assert hk.userdata["height_cm"] == pytest.approx(180)
    assert hk.userdata["weight_kg"] == pytest.approx(70.0, abs=0.01)
    n = {k: len(v["t0"]) for k, v in hk.records.items()}
    assert n == {"steps": 2, "bpm": 4, "sleep": 4, "rhr": 0, "hrv": 0, "weight": 1, "height": 1}
    # exact UTC instants
    t0 = hk.records["steps"]["t0"][0]
    assert dt.datetime.fromtimestamp(int(t0), dt.timezone.utc) == dt.datetime(2024, 4, 10, 8, 0, tzinfo=dt.timezone.utc)
    assert sorted(hk.records["sleep"]["value"].tolist()) == [2, 3, 6, 7]
    assert hk.tz_tags[ordinal(2024, 4, 11)]["Asia/Ho_Chi_Minh"] == 1
    assert len(hk.workouts) == 2


def test_classify(export_zip):
    hk = parse_export(export_zip)
    c = {(s["source"], s["model"]): (s["cls"], s["dev"]) for s in classify_sources(hk.sources)}
    assert c[("Tim’s iPhone", "iPhone")] == ("mobile", "iPhone")
    assert c[("Tim’s Apple Watch", "Watch")] == ("wearable", "Apple_Watch")
    assert c[("Tim’s Apple Watch", "")] == ("wearable", "Apple_Watch")      # sleep without model: same name
    assert c[("Health Import", "Watch")] == ("wearable", "Apple_Watch")
    assert c[("Health Import", "")] == ("mobapp", "Health_Import")
    assert c[("Sleep++", "")] == ("mobapp", "Sleep++")
    assert c[("Withings", "")] == ("wearable", "Withings")
    override = classify_sources(hk.sources, {"Sleep++": "wearable"})
    assert [s["cls"] for s in override if s["source"] == "Sleep++"] == ["wearable"]


def test_process(export_zip, tmp_path):
    out = tmp_path / "out"
    run = process(export_zip, out)
    assert run["user"] == "Tim"
    for g in ("all", "mobile", "wearable", "mobapp", "iPhone", "Apple_Watch", "Sleep++", "Withings"):
        assert (out / f"{g}.npz").exists(), g
    ref = None
    for f in out.glob("*.npz"):
        d = np.load(f)
        assert len(d["idate"]) % 7 == 0
        assert dt.date.fromordinal(int(d["idate"][0])).weekday() == 0
        ref = d["idate"] if ref is None else ref
        assert np.array_equal(ref, d["idate"])
        assert str(d["steps_clock"]) == "UTC" and str(d["sleep_clock"]) == "UTC" and str(d["bpm_clock"]) == "UTC"
    a = np.load(out / "all.npz")
    i = int(np.flatnonzero(a["idate"] == ordinal(2024, 4, 10))[0])
    # steps: max of iPhone (100) and Watch (120), not the sum
    assert a["steps"][i].sum() == 120
    assert np.load(out / "mobile.npz")["steps"][i].sum() == 100
    # bpm: 80 and 90 in the same minute -> mean 85, at 08:05 UTC
    assert a["bpm"][i, 8 * 60 + 5] == 85
    # sleep: deep wins over in-bed; in bed until 05:00 UTC
    assert a["sleep"][i - 1, 21 * 60] == 2                      # in bed from 21:00 UTC
    assert a["sleep"][i - 1, 23 * 60 + 30] == 7                 # 01:30 local = 23:30 UTC previous day
    assert a["sleep"][i, 30] == 2
    assert a["sleep"][i, 4 * 60 + 59] == 2 and a["sleep"][i, 5 * 60] == 0
    assert a["weight"][i] == 70
    # tz: tag on both days, NaN elsewhere
    assert a["tz"][i] == 120 and a["tz_src"][i] == tzm.TZ_SRC["tag"]
    assert a["tz"][i + 1] == 420
    assert np.isnan(a["tz"][i + 3]) and a["tz_src"][i + 3] == 0     # 04-12 has the GPS route
    assert str(a["dob"]) == "1980-01-02" and float(a["height_cm"]) == pytest.approx(180)
    u = json.load(open(out / "userdata.json", encoding="utf-8"))
    assert u["user"] == "Tim" and len(u["sources"]) == len(parse_export(export_zip).sources)
    assert (out / "weight.csv").read_text().count("\n") == 2


def test_localize(export_zip, tmp_path):
    from mhealthdata import places
    utc = tmp_path / "utc"
    loc = tmp_path / "loc"
    process(export_zip, utc)
    run = process(export_zip, loc, localize=True)
    a, b = np.load(utc / "all.npz"), np.load(loc / "all.npz")
    assert all(str(b[k + "_clock"]) == "Local" for k in ("steps", "sleep", "bpm"))
    assert not np.isnan(b["tz"]).any()
    assert b["steps"].sum() == a["steps"].sum()
    i = int(np.flatnonzero(b["idate"] == ordinal(2024, 4, 10))[0])
    assert b["steps"][i, 10 * 60: 10 * 60 + 10].sum() == 120        # 10:00 local Madrid
    assert b["sleep"][i, 1 * 60 + 30] == 7                         # deep sleep 01:30 local
    assert b["sleep"][i + 2, 2 * 60 + 30] == 3                     # REM 19:30 UTC 04-11 = 02:30 local 04-12
    assert b["tz_src"][i - 2] == tzm.TZ_SRC["guessed"] and b["tz"][i - 2] == 120   # 04-09 itself is tagged (in-bed record)
    assert b["tz_src"][i + 4] == tzm.TZ_SRC["guessed"] and b["tz"][i + 4] == 420
    assert run["tz_days_by_source_after_localize"]["guessed"] == len(b["idate"]) - 3 - places.gps_available()


def test_fill_nearest_tie_goes_earlier():
    tz = np.array([np.nan, 60, np.nan, np.nan, 180, np.nan], np.float32)
    src = np.where(np.isnan(tz), 0, 2).astype(np.uint8)
    f, s = tzm.fill_nearest(tz, src)
    assert f.tolist() == [60, 60, 60, 180, 180, 180]
    assert s.tolist() == [7, 2, 7, 7, 2, 7]
    with pytest.raises(ValueError):
        tzm.fill_nearest(np.full(3, np.nan, np.float32), np.zeros(3, np.uint8))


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


def test_cli_batch(tmp_path):
    root = tmp_path / "HEALTHKIT"
    for u in ("A", "B"):
        (root / u).mkdir(parents=True)
        make_zip(root / u / "export.zip", xml_name="export.xml")
    main(["healthkit", str(root), str(tmp_path / "WORK"), "-q", "-l"])
    for u in ("A", "B"):
        run = json.load(open(tmp_path / "WORK" / u / "run.json"))
        assert run["user"] == u and run["localized"]


def test_workouts_and_locations(export_zip, tmp_path):
    import csv
    from mhealthdata import places
    out = tmp_path / "out"
    run = process(export_zip, out)
    assert run["workout_routes"] == 1
    w = list(csv.DictReader(open(out / "workouts.csv", encoding="utf-8")))
    assert [x["type"] for x in w] == ["Walking", "Running"]
    a, b = w
    assert a["start_utc"] == "2024-04-10 16:00:00" and a["start_local"] == "2024-04-10 18:00:00"
    assert a["tz_src"] == "tag" and a["tz_name"] == "Europe/Madrid"
    assert float(a["distance_m"]) == 3500 and float(a["avg_hr"]) == 101 and float(a["max_hr"]) == 130
    assert float(a["temperature_c"]) == 20 and float(a["humidity_pct"]) == 65
    assert a["has_route"] == "no" and a["device_class"] == "wearable"
    assert float(b["duration_min"]) == 30 and float(b["distance_m"]) == 5000 and float(b["calories_kcal"]) == 300
    assert b["has_route"] == "yes"
    text = (out / "workouts.csv").read_text() + (out / "locations.csv").read_text()
    assert "106.7" not in text and "10.78" not in text            # no coordinates written
    loc = {r["date"]: r for r in csv.DictReader(open(out / "locations.csv", encoding="utf-8"))}
    assert loc["2024-04-10"]["tz_name"] == "Europe/Madrid" and loc["2024-04-10"]["country"] == "ES"
    assert loc["2024-04-10"]["place_src"] == "tag"
    assert loc["2024-04-08"]["place_src"] == "" and loc["2024-04-08"]["tz_offset_min"] == ""
    if places.gps_available():
        assert b["tz_src"] == "gps" and b["tz_offset_min"] == "420" and b["country"] == "VN"
        assert loc["2024-04-12"]["place_src"] == "gps" and loc["2024-04-12"]["tz_src"] == "gps"
    # with -l every day has an offset and a place
    run = process(export_zip, tmp_path / "loc", localize=True)
    loc = list(csv.DictReader(open(tmp_path / "loc" / "locations.csv", encoding="utf-8")))
    assert all(r["tz_offset_min"] != "" and r["tz_name"] != "" for r in loc)
    assert loc[0]["place_src"] == "guessed" and loc[0]["tz_src"] == "guessed"
