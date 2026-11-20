"""The Python API (mhealthdata.HealthkitLoader & co.) matches the files written by process()."""

import numpy as np
import pytest

import mhealthdata
import test_healthkit, test_samsung, test_fitbit   # sibling test modules (pytest puts tests/ on sys.path)


@pytest.mark.parametrize("cls, maker, name", [
    (mhealthdata.HealthkitLoader, test_healthkit.make_zip, "export.zip"),
    (mhealthdata.ShealthLoader, test_samsung.make_export, "export.zip"),
    (mhealthdata.FitbitLoader, test_fitbit.make_export, "MyFitbitData.zip"),
])
def test_loader_matches_files(tmp_path, cls, maker, name):
    z = maker(tmp_path / name)
    wd = mhealthdata.load(z)
    assert type(wd) is cls
    assert wd.devices[:4] == ["all", "mobile", "wearable", "mobapp"]
    run = wd.save(tmp_path / "out")
    assert {f[:-4] for f in run["files"] if f.endswith(".npz")} == set(wd.devices)
    for localize in (False, True):
        out = tmp_path / ("loc" if localize else "out")
        if localize:
            wd.save(out, localize=True)
        for dev in wd.devices:
            a = wd.get_device_data(dev, localize=localize)
            b = np.load(out / f"{dev}.npz")
            assert set(a) == set(b.files)
            for k in a:
                assert np.array_equal(np.asarray(a[k]), b[k], equal_nan=a[k].dtype.kind == "f"), (dev, k)
    with pytest.raises(KeyError):
        wd.get_device_data("nope")


def test_legacy_is_deprecated(tmp_path):
    pytest.importorskip("matplotlib")           # legacy needs the [legacy] extra
    from mhealthdata import legacy
    with pytest.warns(DeprecationWarning):
        try:
            legacy.HealthkitLoader(tmp_path)
        except Exception:
            pass
