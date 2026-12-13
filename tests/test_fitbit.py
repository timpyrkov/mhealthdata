"""Tests for the Fitbit reader on a tiny synthetic export (local sleep, UTC steps and HR)."""

import json
import zipfile
import datetime as dt

import numpy as np

from mhealthdata import fitbit
from mhealthdata.tz import TZ_SRC

OFFSET = 120          # the user lives at UTC+2
DAYS = [dt.date(2024, 4, 8) + dt.timedelta(days=k) for k in range(5)]


def mdy(t):
    return t.strftime("%m/%d/%y %H:%M:%S")


def make_export(path):
    steps, hr, sleep = [], [], []
    for k_day, d in enumerate(DAYS):
        short = 2 * k_day        # minutes: real nights differ; a repeated night is a manual entry
        # local night 23:00 -> 07:00 = UTC 21:00 -> 05:00; data of the UTC day before ``d``
        for k in range(0, 24 * 60, 2):
            t = dt.datetime.combine(d, dt.time()) - dt.timedelta(days=1) + dt.timedelta(minutes=k)
            asleep = t.hour >= 21 or t.hour < 5
            hr.append({"dateTime": mdy(t), "value": {"bpm": 55 if asleep else 85, "confidence": 2}})
            steps.append({"dateTime": mdy(t), "value": "0" if asleep else "40"})
        start = dt.datetime.combine(d, dt.time(23, 0)) - dt.timedelta(days=1)
        sleep.append({
            "logId": int(d.strftime("%Y%m%d")), "dateOfSleep": d.isoformat(), "mainSleep": True,
            "startTime": start.strftime("%Y-%m-%dT%H:%M:%S.000"),
            "endTime": (start + dt.timedelta(hours=8, minutes=-short)).strftime("%Y-%m-%dT%H:%M:%S.000"),
            "type": "stages",
            "levels": {"data": [
                {"dateTime": start.strftime("%Y-%m-%dT%H:%M:%S.000"), "level": "light", "seconds": 4 * 3600},
                {"dateTime": (start + dt.timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%S.000"),
                 "level": "deep", "seconds": 4 * 3600 - 60 * short}],
                "shortData": [{"dateTime": (start + dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.000"),
                               "level": "wake", "seconds": 120}]}})
    root = "MyFitbitData/User"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{root}/Physical Activity/steps-2024-04-07.json", json.dumps(steps))
        zf.writestr(f"{root}/Physical Activity/heart_rate-2024-04-07.json", json.dumps(hr, indent=2))
        zf.writestr(f"{root}/Sleep/sleep-2024-04-07.json", json.dumps(sleep))
        zf.writestr(f"{root}/Physical Activity/resting_heart_rate-2024-04-07.json", json.dumps(
            [{"dateTime": "04/08/24 00:00:00", "value": {"date": "04/08/24", "value": 52.4, "error": 1}},
             {"dateTime": "04/09/24 00:00:00", "value": {"date": None, "value": 0.0, "error": 0}}]))
        zf.writestr(f"{root}/Personal & Account/weight-2024-04-07.json", json.dumps(
            [{"logId": 1, "weight": 165.3, "date": "04/09/24", "time": "23:59:59", "source": "API"}]))
        zf.writestr(f"{root}/Physical Activity/exercise-0.json", json.dumps(
            [{"activityName": "Walk", "startTime": "04/09/24 18:00:00", "duration": 1800000,
              "activeDuration": 1800000, "calories": 120, "averageHeartRate": 95, "steps": 3000,
              "distance": 2.5, "distanceUnit": "Kilometer"}]))
        zf.writestr(f"{root}/Personal & Account/Profile.csv",
                    "id,full_name,email_address,date_of_birth,timezone,gender,height,weight,height_unit\n"
                    "X,Some One,a@b.c,1980-02-03,Europe/Madrid,FEMALE,170.0,75.0,METRIC\n")
        zf.writestr(f"__MACOSX/{root}/Physical Activity/._steps-2024-04-07.json", "junk")
    return path


def test_fitbit(tmp_path):
    z = make_export(tmp_path / "MyFitbitData.zip")
    assert fitbit.is_fitbit_export(z)
    run = fitbit.process(z, tmp_path / "out", user="U")
    out = tmp_path / "out"
    assert run["clocks"] == {"steps": "UTC", "sleep": "Local", "bpm": "UTC"}
    assert run["sleep_nights"]["aligned"] == len(DAYS)
    a = np.load(out / "All.npz")
    assert len(a["idate"]) % 7 == 0
    assert dt.date.fromordinal(int(a["idate"][0])).weekday() == 0   # Monday
    assert dt.date.fromordinal(int(a["idate"][-1])).weekday() == 6  # Sunday
    assert set(f.name for f in out.glob("*.npz")) == {"All.npz", "Wearable.npz", "Fitbit.npz"}
    assert "workout" not in a.files and "hrv" not in a.files and "location" not in a.files
    i = int(np.flatnonzero(a["idate"] == DAYS[1].toordinal())[0])
    # sleep on the local clock: light from 23:00 the evening before, wake 00:00-00:02, deep 03:00-07:00
    assert a["sleep"][i - 1, 23 * 60 + 30] == 5
    assert a["sleep"][i, 0] == 1 and a["sleep"][i, 2] == 5
    assert a["sleep"][i, 5 * 60] == 7 and a["sleep"][i, 7 * 60] == 0
    # steps and HR on UTC: asleep 21:00-05:00 UTC
    assert a["steps"][i, 6 * 60] > 0 and a["steps"][i, 3 * 60] == 0
    assert a["bpm"][i, 3 * 60] == 55 and a["bpm"][i, 12 * 60] == 85
    # tz from the alignment of the two clocks
    assert a["tz"][i] == OFFSET and a["tz_src"][i] == TZ_SRC["aligned"]
    assert a["rhr"][int(np.flatnonzero(a["idate"] == DAYS[0].toordinal())[0])] == 52
    assert a["weight"][i] == 75                         # 165.3 lb
    meta = json.loads(str(a["metadata"]))
    assert meta["dob"] == "1980-02-03" and meta["sex"] == "female"
    assert {p.suffix for p in out.iterdir()} == {".npz"}
    assert "Some One" not in str(a["metadata"])
    # -l: steps and HR move to local time, sleep stays
    fitbit.process(z, tmp_path / "loc", localize=True)
    b = np.load(tmp_path / "loc" / "All.npz")
    clocks = json.loads(str(b["metadata"]))
    assert all(clocks[k + "_clock"] == "Local" for k in ("steps", "sleep", "bpm"))
    assert np.array_equal(a["sleep"], b["sleep"])
    assert b["bpm"][i, 5 * 60] == 55 and b["bpm"][i, 8 * 60] == 85      # asleep until 07:00 local
