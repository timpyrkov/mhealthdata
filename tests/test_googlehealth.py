"""Google Health Takeout: UTC series, stamped offsets, and older local sleep sessions."""

import json
import zipfile
import datetime as dt

import numpy as np

from mhealthdata import googlehealth
from mhealthdata.parsers import gps_zone
from mhealthdata.tz import TZ_SRC

OFFSET = 120
DAYS = [dt.date(2024, 4, 8) + dt.timedelta(days=k) for k in range(4)]
ROOT = "Takeout/Google Health"


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def make_export(path):
    steps, hr = ["timestamp,steps,data source"], ["timestamp,beats per minute,data source"]
    for d in DAYS:
        for k in range(0, 24 * 60, 2):
            t = dt.datetime.combine(d, dt.time()) + dt.timedelta(minutes=k)
            asleep = t.hour >= 21 or t.hour < 5
            steps.append(f"{iso(t)},{0 if asleep else 40},Charge 6")
            hr.append(f"{iso(t)},{55 if asleep else 85},Charge 6")
    noon = dt.datetime(2024, 4, 9, 12, 0)
    steps.append(f"{iso(noon)},15,MobileTrack")
    files = {
        f"{ROOT}/Physical Activity_GoogleData/Steps/steps_2024-04-08.csv": "\n".join(steps) + "\n",
        f"{ROOT}/Physical Activity_GoogleData/Heart Rate/heart_rate_2024-04-08.csv": "\n".join(hr) + "\n",
        f"{ROOT}/Health Fitness Data_GoogleData/UserSleepStages_2024-04-08.csv": (
            "sleep_id,sleep_stage_type,start_utc_offset,sleep_stage_start,end_utc_offset,sleep_stage_end\n"
            "1,LIGHT,+02:00,2024-04-08T21:00:00Z,+02:00,2024-04-09T01:00:00Z\n"
            "1,DEEP,+02:00,2024-04-09T01:00:00Z,+02:00,2024-04-09T05:00:00Z\n"),
        f"{ROOT}/Health Fitness Data_GoogleData/UserSleeps_2024-04-08.csv": (
            "sleep_id,sleep_type,start_utc_offset,sleep_start,end_utc_offset,sleep_end\n"
            "1,STAGES,+00:00,2024-04-08T23:00:00Z,+00:00,2024-04-09T07:00:00Z\n"
            "2,CLASSIC,+00:00,2024-04-09T23:00:00Z,+00:00,2024-04-10T07:00:00Z\n"
            "3,CLASSIC,+02:00,2024-04-10T21:00:00Z,+02:00,2024-04-11T05:00:00Z\n"),
        f"{ROOT}/Health Fitness Data_GoogleData/UserExercises_2024-04-08.csv": (
            "exercise_start,exercise_end,utc_offset,activity_name\n"
            "2024-04-09T10:00:00Z,2024-04-09T10:20:00Z,+02:00,Outdoor Walk\n"
            "2024-04-09T16:00:00Z,2024-04-09T16:30:00Z,+02:00,Outdoor Run\n"),
        f"{ROOT}/Physical Activity_GoogleData/Daily Resting Heart Rate/daily_resting_heart_rate.csv": (
            "timestamp,beats per minute,data source\n"
            "2024-04-09T00:00:00Z,52.4,Google Health App\n"),
        f"{ROOT}/Physical Activity_GoogleData/Weight/weight.csv": (
            "timestamp,weight grams,data source\n"
            "2024-04-09T12:00:00Z,73150,Aria\n"),
        f"{ROOT}/Physical Activity_GoogleData/Height/height.csv": (
            "timestamp,height millimeters,data source\n"
            "2015-09-21T00:00:00Z,1750,Google Health App\n"),
        f"{ROOT}/Physical Activity_GoogleData/Gps Location/gps_location_2024-04-09.csv": (
            "timestamp,latitude,longitude,altitude,data source\n"
            "2024-04-09T12:00:00Z,40.4168,-3.7038,667,Charge 6\n"),
        f"{ROOT}/User Profile_GoogleData/user_profile.csv": (
            "birthday,gender,timezone,email,first_name\n"
            "1980-02-03,SEX_FEMALE,Europe/Madrid,a@b.c,Some One\n"),
    }
    with zipfile.ZipFile(path, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text)
    return path


def test_googlehealth(tmp_path):
    z = make_export(tmp_path / "takeout.zip")
    assert googlehealth.is_googlehealth_export(z)
    run = googlehealth.process(z, tmp_path / "out", user="U")
    assert run["clocks"] == {"steps": "UTC", "sleep": "UTC", "bpm": "UTC"}
    assert run["sleep_classic_shifted"] == 1
    assert run["warnings"] == []
    out = tmp_path / "out"
    assert {p.name for p in out.glob("*.npz")} == {
        "All.npz", "Mobile.npz", "Wearable.npz", "Aria.npz", "Charge_6.npz", "MobileTrack.npz"}
    a = np.load(out / "All.npz")
    assert a.files[0] == "idate" and a.files[-1] == "metadata"
    assert len(a["idate"]) % 7 == 0
    assert dt.date.fromordinal(int(a["idate"][0])).weekday() == 0
    i8 = int(np.flatnonzero(a["idate"] == DAYS[0].toordinal())[0])
    i9 = i8 + 1
    i10 = i8 + 2
    # stages are UTC: light 21:00, deep 01:00. The +00:00 session clock is not used.
    assert a["sleep"][i8, 21 * 60 + 30] == 5
    assert a["sleep"][i9, 2 * 60] == 7 and a["sleep"][i9, 5 * 60] == 0
    # classic +00:00 session was local and is now UTC 21:00-05:00
    assert a["sleep"][i9, 21 * 60] == 6 and a["sleep"][i9, 19 * 60] == 0
    # a session stamped +02:00 is already UTC, so 21:00 stays 21:00
    assert a["sleep"][i10, 21 * 60] == 6 and a["sleep"][i10, 19 * 60] == 0
    assert a["steps"][i9, 3 * 60] == 0 and a["steps"][i9, 12 * 60] > 0
    assert a["bpm"][i9, 3 * 60] == 55 and a["bpm"][i9, 12 * 60] == 85
    assert a["tz"][i9] == OFFSET and a["tz_src"][i9] == TZ_SRC["record"]
    assert a["tz"][i10] == OFFSET
    assert a["rhr"][i9] == 52
    assert a["weight"][i9] == 73
    assert "hrv" not in a.files
    # Outdoor Walk is ignored; the run starts at 18:00 local
    assert a["workout"][i9] == 18 * 60
    charge = np.load(out / "Charge_6.npz")
    assert "sleep" in charge.files and "rhr" in charge.files and "weight" not in charge.files
    assert "steps" not in np.load(out / "Aria.npz").files
    meta = json.loads(str(a["metadata"]))
    assert meta["platform"] == "GoogleHealth"
    assert meta["dob"] == "1980-02-03" and meta["sex"] == "female" and meta["height_cm"] == 175
    assert "Some One" not in str(a["metadata"]) and "a@b.c" not in str(a["metadata"])
    zone = gps_zone(40.4168, -3.7038)
    if zone:
        assert a["location"][i9] == zone
    else:
        assert "location" not in a.files

    googlehealth.process(z, tmp_path / "loc", localize=True)
    b = np.load(tmp_path / "loc" / "All.npz")
    clocks = json.loads(str(b["metadata"]))
    assert all(clocks[k + "_clock"] == "Local" for k in ("steps", "sleep", "bpm"))
    assert b["sleep"][i8, 23 * 60] == 5
    assert b["bpm"][i9, 5 * 60] == 55 and b["bpm"][i9, 14 * 60] == 85
