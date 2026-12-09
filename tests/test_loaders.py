"""The Python API (mhealthdata.AppleHealthLoader & co.) matches the files written by process()."""

import json

import numpy as np
import pytest

import mhealthdata
import test_applehealth, test_samsunghealth, test_fitbit, test_googlehealth   # sibling test modules (pytest puts tests/ on sys.path)


@pytest.mark.parametrize("cls, maker, name, platform, label", [
    (mhealthdata.AppleHealthLoader, test_applehealth.make_zip, "export.zip", "applehealth", "AppleHealth"),
    (mhealthdata.SamsungHealthLoader, test_samsunghealth.make_export, "export.zip", "samsunghealth", "SamsungHealth"),
    (mhealthdata.FitbitLoader, test_fitbit.make_export, "MyFitbitData.zip", "fitbit", "Fitbit"),
    (mhealthdata.GoogleHealthLoader, test_googlehealth.make_export, "takeout.zip", "googlehealth", "GoogleHealth"),
])
def test_loader_matches_files(tmp_path, cls, maker, name, platform, label):
    z = maker(tmp_path / name)
    wd = cls(z)
    assert type(wd) is cls
    assert type(mhealthdata.parsers._load(z)) is cls
    assert wd.platform == platform
    assert wd.devices[0] == "All"
    run = wd.save(tmp_path / "out")
    assert run["platform"] == platform
    assert {f[:-4] for f in run["files"] if f.endswith(".npz")} == set(wd.devices)
    assert json.loads(str(np.load(tmp_path / "out" / "All.npz")["metadata"]))["platform"] == label
    for localize in (False, True):
        out = tmp_path / ("loc" if localize else "out")
        if localize:
            wd.save(out, localize=True)
        for dev in wd.devices:
            a = wd.get_device_data(dev, localize=localize)
            b = np.load(out / f"{dev}.npz")
            order = ["idate", "steps", "sleep", "bpm", "rhr", "hrv", "weight", "workout", "location",
                     "tz", "tz_src", "metadata"]
            assert list(b.files) == [k for k in order if k in b.files]
            assert b.files[0] == "idate" and b.files[-1] == "metadata"
            assert set(a) == set(b.files)
            for k in a:
                assert np.array_equal(np.asarray(a[k]), b[k], equal_nan=a[k].dtype.kind == "f"), (dev, k)
    with pytest.raises(KeyError):
        wd.get_device_data("nope")


def test_decode_dicts():
    assert mhealthdata.get_sleep_dict() == {
        0: "none", 1: "awake", 2: "in_bed", 3: "rem", 4: "restless", 5: "light", 6: "asleep", 7: "deep",
    }
    assert mhealthdata.get_tz_src_dict() == {
        0: "none", 1: "record", 2: "tag", 3: "gps", 4: "export", 5: "aligned", 6: "file", 7: "guessed",
    }
    assert not hasattr(mhealthdata, "load")
    for old in ("SHealthLoader", "ShealthLoader", "HealthkitLoader"):
        assert not hasattr(mhealthdata, old)


def test_save_npz_puts_idate_first(tmp_path):
    from mhealthdata.export import save_npz
    path = tmp_path / "x.npz"
    save_npz(path, {"steps": np.array([1, 2]), "idate": np.array([10, 11]), "tz": np.array([0.0, 60.0])})
    loaded = np.load(path)
    assert loaded.files == ["idate", "steps", "tz"]
    assert np.array_equal(loaded["idate"], [10, 11])
    assert np.array_equal(loaded["steps"], [1, 2])
