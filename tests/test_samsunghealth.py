"""Tests for the Samsung Health reader on a tiny synthetic export."""

import datetime as dt
import json
import zipfile

import numpy as np

from mhealthdata import samsunghealth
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
    # Stages are tagged with the phone, as on a Galaxy Fit3 export. The session S1 is the watch,
    # and the stages must follow the session rather than the phone.
    n, c = _csv("sleep_stage", ["start_time", "sleep_id", "stage", "time_offset", "deviceuuid", "end_time"], [
        ["2024-04-09 22:00:00.000", "S1", 40003, "UTC+0200", "PHONE1", "2024-04-09 23:00:00.000"],
        ["2024-04-09 23:00:00.000", "S1", 40001, "UTC+0200", "PHONE1", "2024-04-09 23:10:00.000"]],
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
        ["T1.binning_data.json", "WATCH1", 50, "2024-04-11 00:00:00.000"]])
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


def test_samsunghealth(tmp_path):
    from mhealthdata import parsers
    z = make_export(tmp_path / "export.zip")
    assert samsunghealth.is_samsunghealth_export(z)
    run = samsunghealth.process(z, tmp_path / "out", user="U")
    out = tmp_path / "out"
    assert run["clocks"] == {"steps": "Local", "sleep": "UTC", "bpm": "UTC"}
    a = np.load(out / "All.npz")
    clocks = json.loads(str(a["metadata"]))
    assert clocks["steps_clock"] == "Local" and clocks["sleep_clock"] == "UTC"
    assert len(a["idate"]) % 7 == 0
    assert dt.date.fromordinal(int(a["idate"][0])).weekday() == 0   # Monday
    assert dt.date.fromordinal(int(a["idate"][-1])).weekday() == 6  # Sunday
    i = int(np.flatnonzero(a["idate"] == 738986)[0])          # 2024-04-10
    # steps: local 10:00, 100 steps over 10 minutes; Combined device ignored (not 200)
    assert a["steps"][i, 600:610].sum() == 100 and a["steps"].sum() == 150
    assert a["steps"][i + 1, 0:10].sum() == 50                # from step_daily_trend
    assert np.load(out / "Mobile.npz")["steps"].sum() == 100
    assert np.load(out / "Wearable.npz")["steps"].sum() == 50
    # bpm UTC, mean of the same minute
    assert a["bpm"][i, 8 * 60 + 5] == 85
    # sleep: deep stage, then awake; session S1 has stages so it is not drawn; S2 has none -> asleep.
    # S1's stages were tagged with the phone and follow the watch session instead.
    assert a["sleep"][i - 1, 22 * 60 + 30] == 7 and a["sleep"][i - 1, 23 * 60 + 5] == 1
    assert a["sleep"][i - 1, 21 * 60 + 30] == 0
    assert a["sleep"][i, 21 * 60] == 6
    w = np.load(out / "Wearable.npz")
    m = np.load(out / "Mobile.npz")
    assert w["sleep"][i - 1, 22 * 60 + 30] == 7 and w["sleep"][i, 21 * 60] == 0
    assert m["sleep"][i - 1].sum() == 0 and m["sleep"][i, 21 * 60] == 6
    assert a["weight"][i] == 72 or a["weight"][i] == 73
    # tz from the records' own offsets
    assert a["tz"][i] == 120 and a["tz_src"][i] == TZ_SRC["record"]
    assert a["tz"][i + 1] == 420
    assert clocks["dob"] == "1985-01-01" and clocks["sex"] == "female" and clocks["height_cm"] == 168
    assert {p.suffix for p in out.iterdir()} == {".npz"}
    assert "+34000" not in str(a["metadata"])                 # phone number never copied
    if parsers.gps_available():
        assert a["location"][i] == "Europe/Madrid"
        assert "41.39" not in a["location"].tolist()
    # -l: steps stay, sleep and bpm move to local
    samsunghealth.process(z, tmp_path / "loc", localize=True)
    b = np.load(tmp_path / "loc" / "All.npz")
    assert np.array_equal(a["steps"], b["steps"])
    assert b["bpm"][i, 10 * 60 + 5] == 85
    assert b["sleep"][i, 0 * 60 + 30] == 7                    # 22:30 UTC + 2 h


def test_samsunghealth_extracted_folder_and_orphan_json(tmp_path):
    """Extracted folder (including nested subfolders and unreferenced JSONs) matches the zip."""
    from mhealthdata import SamsungHealthLoader, parsers

    z = make_export(tmp_path / "export.zip")
    folder = tmp_path / "data"
    with zipfile.ZipFile(z) as zf:
        zf.extractall(folder)

    # Add an unreferenced/orphan binning JSON (not listed in any CSV) to ensure no KeyError.
    orphan = folder / ROOT / "jsons" / "com.samsung.shealth.tracker.pedometer_day_summary" / "0" / "orphan.binning_data.json"
    orphan.parent.mkdir(parents=True, exist_ok=True)
    orphan.write_text(json.dumps([{"mStepCount": 999} for _ in range(144)]), encoding="utf-8")

    # Add a sibling folder so Archive does not unwrap the single subfolder.
    (folder / "extra").mkdir()

    assert samsunghealth.is_samsunghealth_export(folder)
    arch = parsers.Archive(folder)
    try:
        assert all("\\" not in n for n in arch.names)
        assert "P1.binning_data.json" in arch.base
    finally:
        arch.close()

    from_zip = SamsungHealthLoader(z)
    from_dir = SamsungHealthLoader(folder)
    assert from_dir.warnings == []
    assert from_dir.devices == from_zip.devices
    for dev in ("All", "Mobile", "Wearable"):
        dz = from_zip.get_device_data(dev)
        dd = from_dir.get_device_data(dev)
        assert set(dd) == set(dz)
        for k in dz:
            assert np.array_equal(np.asarray(dd[k]), np.asarray(dz[k]), equal_nan=np.asarray(dz[k]).dtype.kind == "f")


def test_archive_normalizes_windows_separators(tmp_path, monkeypatch):
    """Archive normalizes backslash separators from os.path.relpath and restores os.sep on read()."""
    import os
    from types import SimpleNamespace
    from mhealthdata import parsers

    z = make_export(tmp_path / "export.zip")
    folder = tmp_path / "extracted"
    with zipfile.ZipFile(z) as zf:
        zf.extractall(folder)

    joined_relpaths = []

    def win_relpath(p, start):
        return os.path.relpath(p, start).replace("/", "\\")

    def tracking_join(*parts):
        if len(parts) == 2 and parts[0] == arch_path_box[0]:
            joined_relpaths.append(parts[1])
        return os.path.join(*parts)

    arch_path_box = [None]
    fake_os = SimpleNamespace(
        sep="\\",
        listdir=os.listdir,
        walk=os.walk,
        path=SimpleNamespace(
            expanduser=os.path.expanduser,
            isdir=os.path.isdir,
            join=tracking_join,
            relpath=win_relpath,
        ),
    )
    monkeypatch.setattr(parsers, "os", fake_os)

    arch = samsunghealth.Archive(folder)
    try:
        arch_path_box[0] = arch.path
        assert arch.csv_name("device_profile") is not None
        assert "P1.binning_data.json" in arch.base
        assert all("\\" not in n for n in arch.names)
        if os.name == "nt":
            assert arch.json("P1.binning_data.json") is not None
            assert joined_relpaths and all("/" not in p for p in joined_relpaths)
        else:
            # Verify Archive.read() translates POSIX '/' back to fake_os.sep before os.path.join.
            try:
                arch.read(arch.base["P1.binning_data.json"])
            except OSError:
                pass
            assert joined_relpaths and all("/" not in p and "\\" in p for p in joined_relpaths)
    finally:
        arch.close()


def test_archive_windows_extended_length_path(tmp_path):
    """Archive.read() succeeds on Windows extended-length (\\\\?\\) directory roots."""
    import os
    import pytest
    from mhealthdata import SamsungHealthLoader

    if os.name != "nt":
        pytest.skip("Windows extended-length (\\\\?\\) paths are NT-specific")

    z = make_export(tmp_path / "export.zip")
    folder = tmp_path / "ext"
    with zipfile.ZipFile(z) as zf:
        zf.extractall(folder)

    ext_root = "\\\\?\\" + os.path.abspath(folder)
    arch = samsunghealth.Archive(ext_root)
    try:
        bins = arch.json("P1.binning_data.json")
        assert isinstance(bins, list) and len(bins) == 144
    finally:
        arch.close()

    wd = SamsungHealthLoader(ext_root)
    assert wd.warnings == []
    assert wd.get_device_data("All")["steps"].sum() == 150
