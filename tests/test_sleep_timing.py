"""scripts/find_my_sleep_timing.py: sleep periods and averaging of times of day across midnight."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import find_my_sleep_timing as st  # noqa: E402


def test_midnight_rollover():
    assert st.unwrap_times([10, 20, 1430], st.circular_reference([10, 20, 1430])).tolist() == [10, 20, -10]
    m, sd = st.circular_mean_std([10, 20, 1430])
    assert m == pytest.approx(20 / 3) and sd == pytest.approx(np.std([10, 20, -10], ddof=1))
    assert st.hhmm(st.circular_mean_std([1430, 10, 20])[0]) == "00:07"
    assert st.circular_mean_std([700, 720, 740]) == (720.0, 20.0)
    rng = np.random.default_rng(0)
    m, sd = st.circular_mean_std(np.mod(rng.normal(1425, 40, 500), 1440))
    assert abs(m - 1425) < 6 and 35 < sd < 45


def test_sleep_periods_and_result(tmp_path):
    s = np.zeros((32, 1440), np.uint8)
    flat = s.reshape(-1)
    for d in range(1, 31):
        i0 = d * 1440 - 30
        flat[i0:i0 + 465] = 5                       # 23:30 -> 07:15
        flat[i0 + 120:i0 + 180] = 0                 # 60-min gap: bridged
        flat[i0 + 200:i0 + 210] = 1                 # awake stage counts as sleep
        flat[d * 1440 + 780:d * 1440 + 960] = 6     # 3-h nap: shorter than SLEEP_DUR_MIN, dropped
    r = st.find_my_sleep_timing(s)
    assert r["Nights"] == 30 and st.hhmm(r["Sleep"]) == "23:30" and st.hhmm(r["Wake"]) == "07:15"
    assert r["Duration"] == 465 and r["SleepStd"] == 0
    assert len(st.sleep_intervals(np.ones((2, 1440)))) == 0          # 48 h: longer than SLEEP_DUR_MAX

    path = tmp_path / "x.npz"
    np.savez(path, idate=np.arange(32), sleep=s)
    assert st.main(["-i", str(path)])["Nights"] == 30
    for bad in ({"steps": s}, {"sleep": s[0]}, {"sleep": np.zeros_like(s)}):
        np.savez(path, **bad)
        with pytest.raises(SystemExit):
            st.main(["-i", str(path)])
