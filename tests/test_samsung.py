"""Tests for the Samsung Health reader on a tiny synthetic export."""

import csv
import json
import zipfile

import numpy as np

from mhealthdata import samsung
from mhealthdata.tz import TZ_SRC

TS = "20240720120000"
ROOT = f"samsunghealth_user_{TS}"


def _csv(cat, header, rows, prefix="com.samsung.shealth"):
    lines = [f"{prefix}.{cat},1,1", ",".join(header) + ","]
    lines += [",".join(str(v) for v in r) + "," for r in rows]
    return f"{ROOT}/{prefix}.{cat}.{TS}.csv", "\n".join(lines) + "\n"


def make_export(path):
    files = {}
    n, c = _csv("device_profile", ["deviceuuid", "device_group", "name", "model", "manufacturer"], [
        ["PHONE1", 360001, "My Device", "SM-G780G", "Samsung"],
        ["WATCH1", 360003, "Galaxy Watch4", "SM-R880", "Samsung"],
        ["COMB", 0, "Combined", "Combined", "Combined"]], prefix="com.samsung.health")
    files[n] = c
    hrp = "com.samsung.health.heart_rate."
    n, c = _csv("tracker.heart_rate", [hrp + k for k in ("start_time", "end_time", "time_offset", "deviceuuid",
                                                           "pkg_name", "heart_rate")], [
        ["2024-04-10 08:05:00.000", "2024-04-10 08:05:00.000", "UTC+0200", "WATCH1", "com.sec.android.app.shealth", 80],
        ["2024-04-10 08:05:20.000", "2024-04-10 08:05:20.000", "UTC+0200", "WATCH1", "com.sec.android.app.shealth", 90],
        ["2024-04-11 08:00:00.000", "2024-04-11 08:00:00.000", "UTC+0700", "WATCH1", "com.sec.android.app.shealth", 60]])
    files[n] = c
    n, c = _csv("sleep_stage", ["start_time", "sleep_id", "stage", "time_offset", "deviceuuid", "end_time"], [
        ["2024-04-09 22:00:00.000", "S1", 40003, "UTC+0200", "WATCH1", "2024-04-09 23:00:00.000"],
        ["2024-04-09 23:00:00.000", "S1", 40001, "UTC+0200", "WATCH1", "2024-04-09 23:10:00.000"]],
        prefix="com.samsung.health")
    files[n] = c
    slp = "com.samsung.health.sleep."
    n, c = _csv("sleep", [slp + k for k in ("start_time", "end_time", "time_offset", "deviceuuid", "datauuid")], [
        ["2024-04-09 21:00:00.000", "2024-04-10 05:00:00.000", "UTC+0200", "WATCH1", "S1"],
        ["2024-04-10 20:00:00.000", "2024-04-10 23:00:00.000", "UTC+0700", "PHONE1", "S2"]])
    files[n] = c
    # steps: local day 2024-04-10 (written as UTC midnight), 100 steps at 10:00-10:10 local
    day = 1712707200000
    bins = [{"mStepCount": 0, "mStartTime": day - 7200000 + 600000 * k} for k in range(144)]
    bins[60]["mStepCount"] = 100
    files[f"{ROOT}/jsons/com.samsung.shealth.tracker.pedometer_day_summary/a/P1.binning_data.json"] = json.dumps(bins)
    files[f"{ROOT}/jsons/com.samsung.shealth.tracker.pedometer_day_summary/a/C1.binning_data.json"] = json.dumps(bins)
    n, c = _csv("tracker.pedometer_day_summary", ["step_count", "binning_data", "deviceuuid", "day_time"], [
        [100, "P1.binning_data.json", "PHONE1", day], [100, "C1.binning_data.json", "COMB", day]])
    files[n] = c
    # the trend file adds a day missing from the summary (watch, 2024-04-11, 50 steps at 00:00 local)
    tb = [{"count": 0} for _ in range(144)]
    tb[0]["count"] = 50
    files[f"{ROOT}/jsons/com.samsung.shealth.step_daily_trend/b/T1.binning_data.json"] = json.dumps(tb)
    n, c = _csv("step_daily_trend", ["binning_data", "deviceuuid", "count", "day_time"], [
        ["T1.binning_data.json", "WATCH1", 50, day + 86400000]])
    files[n] = c
    n, c = _csv("weight", ["start_time", "weight", "time_offset", "deviceuuid"], [
        ["2024-04-10 06:00:00.000", 72.5, "UTC+0200", "WATCH1"]], prefix="com.samsung.health")
    files[n] = c
    n, c = _csv("user_profile", ["text_value", "float_value", "key", "deviceuuid"], [
        [19850101, "", "birth_date", "PHONE1"], ["F", "", "gender", "PHONE1"], ["", 168.0, "height", "PHONE1"],
        ["+34000", "", "phone_number", "PHONE1"]], prefix="com.samsung.health")
    files[n] = c
    ex = "com.samsung.health.exercise."
    n, c = _csv("exercise", [ex + k for k in ("start_time", "end_time", "time_offset", "deviceuuid", "exercise_type",
                                              "duration", "distance", "calorie", "mean_heart_rate",
                                              "max_heart_rate", "location_data")], [
        ["2024-04-10 16:00:00.000", "2024-04-10 17:00:00.000", "UTC+0200", "WATCH1", 1001, 3600000, 3500, 200,
         100, 130, "L1.location_data.json"]])
    files[n] = c
    files[f"{ROOT}/jsons/com.samsung.shealth.exercise/c/L1.location_data.json"] = json.dumps(
        [{"latitude": 41.39, "longitude": 2.17, "start_time": 1}, {"latitude": 41.40, "longitude": 2.18}])
    with zipfile.ZipFile(path, "w") as zf:
        for k, v in files.items():
            zf.writestr(k, v)
    return path


def test_samsung(tmp_path):
    from mhealthdata import places
    z = make_export(tmp_path / "export.zip")
    assert samsung.is_samsung_export(z)
    run = samsung.process(z, tmp_path / "out", user="U")
    out = tmp_path / "out"
    assert run["clocks"] == {"steps": "Local", "sleep": "UTC", "bpm": "UTC"}
    a = np.load(out / "all.npz")
    assert str(a["steps_clock"]) == "Local" and str(a["sleep_clock"]) == "UTC"
    assert len(a["idate"]) % 7 == 0
    i = int(np.flatnonzero(a["idate"] == 738986)[0])          # 2024-04-10
    # steps: local 10:00, 100 steps over 10 minutes; Combined device ignored (not 200)
    assert a["steps"][i, 600:610].sum() == 100 and a["steps"].sum() == 150
    assert a["steps"][i + 1, 0:10].sum() == 50                # from step_daily_trend
    assert np.load(out / "mobile.npz")["steps"].sum() == 100
    assert np.load(out / "wearable.npz")["steps"].sum() == 50
    # bpm UTC, mean of the same minute
    assert a["bpm"][i, 8 * 60 + 5] == 85
    # sleep: deep stage, then awake; session S1 has stages so it is not drawn; S2 has none -> asleep
    assert a["sleep"][i - 1, 22 * 60 + 30] == 7 and a["sleep"][i - 1, 23 * 60 + 5] == 1
    assert a["sleep"][i - 1, 21 * 60 + 30] == 0
    assert a["sleep"][i, 21 * 60] == 6
    assert a["weight"][i] == 72 or a["weight"][i] == 73
    # tz from the records' own offsets
    assert a["tz"][i] == 120 and a["tz_src"][i] == TZ_SRC["record"]
    assert a["tz"][i + 1] == 420
    assert str(a["dob"]) == "1985-01-01" and str(a["sex"]) == "female" and float(a["height_cm"]) == 168
    u = json.load(open(out / "userdata.json", encoding="utf-8"))
    assert "+34000" not in json.dumps(u)                      # phone number never copied
    w = list(csv.DictReader(open(out / "workouts.csv", encoding="utf-8")))
    assert w[0]["type"] == "Walking" and w[0]["start_local"] == "2024-04-10 18:00:00"
    assert float(w[0]["distance_m"]) == 3500 and float(w[0]["avg_hr"]) == 100
    assert "41.39" not in (out / "workouts.csv").read_text()
    if places.gps_available():
        assert w[0]["country"] == "ES" and w[0]["has_route"] == "yes"
    # -l: steps stay, sleep and bpm move to local
    samsung.process(z, tmp_path / "loc", localize=True)
    b = np.load(tmp_path / "loc" / "all.npz")
    assert np.array_equal(a["steps"], b["steps"])
    assert b["bpm"][i, 10 * 60 + 5] == 85
    assert b["sleep"][i, 0 * 60 + 30] == 7                    # 22:30 UTC + 2 h
