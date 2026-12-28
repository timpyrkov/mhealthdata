"""align_clock and the align_to_utc_clock / align_to_local_clock scripts on tiny synthetic samples."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import align_to_local_clock as to_local  # noqa: E402
import align_to_utc_clock as to_utc  # noqa: E402
from mhealthdata.align import align_clock, resolve_clocks  # noqa: E402
from test_tz_fix import _to_utc, _tracks  # noqa: E402

IDATE = np.arange(738000, 738060, dtype=np.int32)
INNER = slice(2 * 1440, 28 * 1440)


def _clocks(meta):
    return {meta[t + "_clock"] for t in ("steps", "sleep", "bpm")}


def _meta(out):
    return json.loads(str(out["metadata"]))


def test_dataset_on_one_local_clock_moves_only_drifted_sleep(tmp_path):
    """FITBIT dataset case: all tracks Local, sleep drifted for a month; labels stay Local."""
    truth = np.full(60, 180)
    truth[30:] = 0
    sleep, _, _, steps, bpm = _tracks(truth)          # steps / bpm on one clock, sleep ahead by truth
    src = tmp_path / "A.npz"
    np.savez(src, idate=IDATE, steps=steps, bpm=bpm, sleep=sleep, rhr=np.full(60, 55, np.uint8))
    outdir = tmp_path / "out"
    outdir.mkdir()
    to_local.main(["-i", str(src), "-o", str(outdir), "-p", "Fitbit", "-c", "Local", "-b", "steps"])
    out = np.load(outdir / "A.npz")
    assert set(out.files) == {"idate", "steps", "bpm", "sleep", "rhr", "sleep_shift", "sleep_shift_conf", "metadata"}
    np.testing.assert_array_equal(out["steps"], steps)
    np.testing.assert_array_equal(out["bpm"], bpm)
    shift = out["sleep_shift"]
    assert (shift[2:28] == -180).all() and (shift[32:] == 0).all()
    assert (out["sleep"].ravel()[INNER] == _to_utc(sleep, -shift).ravel()[INNER]).mean() > 0.99
    np.testing.assert_array_equal(out["sleep"][32:], sleep[32:])
    meta = _meta(out)
    assert meta["platform"] == "Fitbit" and _clocks(meta) == {"Local"}
    assert not list(tmp_path.glob("*.tmp.npz"))


def test_fitbit_raw_to_utc_moves_sleep_by_inferred_tz():
    truth = np.full(60, -300)
    sleep, _, _, steps_utc, bpm_utc = _tracks(truth)
    data = {"idate": IDATE, "steps": steps_utc, "bpm": bpm_utc, "sleep": sleep}
    out, info = align_clock(data, "UTC", platform="Fitbit")
    assert info["baseline"] == "steps" and info["tz"] == "tz_fix"
    np.testing.assert_array_equal(out["steps"], steps_utc)
    assert (out["tz"][2:58] == -300).all() and (out["tz_src"][2:58] == 5).all()
    assert (out["sleep_shift"][2:58] == 300).all()
    assert (out["sleep"].ravel()[INNER] == _to_utc(sleep, truth).ravel()[INNER]).mean() > 0.99
    assert _clocks(_meta(out)) == {"UTC"}


def test_fitbit_raw_to_local_moves_steps_and_bpm_onto_sleep():
    truth = np.full(60, 120)
    sleep, steps, bpm, steps_utc, bpm_utc = _tracks(truth)
    data = {"idate": IDATE, "steps": steps_utc, "bpm": bpm_utc, "sleep": sleep}
    out, info = align_clock(data, "Local", platform="fitbit")
    assert info["baseline"] == "sleep"
    np.testing.assert_array_equal(out["sleep"], sleep)
    assert (out["steps_shift"][2:58] == 120).all() and (out["bpm_shift"][2:58] == 120).all()
    assert (out["steps"].ravel()[INNER] == steps.ravel()[INNER]).mean() > 0.99
    assert _clocks(_meta(out)) == {"Local"}


def test_samsung_with_tz_arrays_to_utc_moves_steps_only():
    truth = np.full(60, 60)
    sleep, steps, bpm, _, bpm_utc = _tracks(truth)
    sleep_utc = _to_utc(sleep, truth)
    meta = json.dumps({"platform": "Fitbit", "steps_clock": "UTC", "sleep_clock": "UTC", "bpm_clock": "UTC"})
    data = {"idate": IDATE, "steps": steps, "bpm": bpm_utc, "sleep": sleep_utc, "metadata": np.str_(meta),
            "tz": np.full(60, 60, np.int16), "tz_src": np.full(60, 1, np.uint8)}
    out, info = align_clock(data, "UTC", platform="SamsungHealth")   # -p wins over metadata
    assert info["tz"] == "file tz" and info["baseline"] == "bpm"
    np.testing.assert_array_equal(out["bpm"], bpm_utc)
    assert (out["steps_shift"] == -60).all()
    assert (out["steps"].ravel()[INNER] == _to_utc(steps, truth).ravel()[INNER]).mean() > 0.99
    meta = _meta(out)
    assert meta["platform"] == "SamsungHealth" and _clocks(meta) == {"UTC"}


def test_clock_keys_win_over_platform_and_metadata():
    meta = np.str_(json.dumps({"steps_clock": "UTC", "sleep_clock": "UTC", "bpm_clock": "UTC"}))
    grid = np.zeros((2, 1440), np.uint8)
    data = {"idate": IDATE[:2], "steps": grid, "sleep": grid, "metadata": meta}
    assert resolve_clocks(data)[1] == {"steps": "UTC", "sleep": "UTC"}
    assert resolve_clocks(data, "Samsung")[1] == {"steps": "Local", "sleep": "UTC"}
    assert resolve_clocks(data, "Samsung", {"steps": "UTC"})[1] == {"steps": "UTC", "sleep": "UTC"}


def test_refusals(tmp_path):
    truth = np.full(10, 0)
    sleep, steps, bpm, _, _ = _tracks(truth)
    data = {"idate": IDATE[:10], "steps": steps, "bpm": bpm, "sleep": sleep}
    with pytest.raises(ValueError, match="clock of steps unknown"):
        align_clock(data, "UTC")
    with pytest.raises(ValueError, match="baseline sleep is on Local"):
        align_clock(data, "UTC", platform="Fitbit", baseline="sleep")
    with pytest.raises(ValueError, match="no time-zone evidence"):
        align_clock(data, "UTC", clocks={"steps": "Local", "sleep": "Local", "bpm": "Local"})
    src = tmp_path / "B.npz"
    np.savez(src, **data)
    with pytest.raises(SystemExit, match="baseline"):
        to_utc.main(["-i", str(src), "-p", "Fitbit", "-b", "sleep"])
    with pytest.raises(SystemExit, match="overwrite"):
        to_utc.main(["-i", str(src), "-o", str(src), "-p", "Fitbit"])
