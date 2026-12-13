import numpy as np

from mhealthdata import tz_fix, tz_fix_sleep_vs_bpm, tz_fix_steps_vs_bpm, tz_fix_steps_vs_sleep


def _tracks(truth, seed=0):
    """Local sleep, steps and heart rate, plus steps and heart rate on UTC (UTC = local - truth)."""
    days = len(truth)
    rng = np.random.default_rng(seed)
    sleep = np.zeros((days, 1440), np.uint8)
    steps = np.zeros((days, 1440), np.uint8)
    bpm = np.zeros((days, 1440), np.uint8)
    for d in range(days):
        sleep[d, :400 + 3 * (d % 7)] = 2                # consecutive nights differ by a few minutes
        walk = rng.random(1440) < 0.25
        walk[:430] = False
        steps[d, walk] = 20
        bpm[d] = np.where(walk, 100, 65) + rng.integers(-3, 4, 1440)
        bpm[d, :420] = 55 + rng.integers(-2, 3, 420)

    def utc(x):
        flat, out = x.ravel(), np.zeros(x.size, x.dtype)
        for d in range(days):
            src = np.arange(d * 1440, (d + 1) * 1440)
            dst = src - truth[d]
            ok = (dst >= 0) & (dst < flat.size)
            out[dst[ok]] = flat[src[ok]]
        return out.reshape(x.shape)

    return sleep, steps, bpm, utc(steps), utc(bpm)


def test_trip_and_change_are_found():
    truth = np.full(120, 180)
    truth[60:67] = 600
    truth[90:] = 120
    sleep, steps, bpm, steps_utc, bpm_utc = _tracks(truth)
    hat, conf = tz_fix(steps_utc, sleep, bpm_utc, "UTC", "Local", "UTC")
    assert np.isfinite(hat).all()
    assert (hat == truth).mean() > 0.95
    assert (hat[61:66] == 600).all() and (hat[92:] == 120).all()
    assert np.nanmedian(conf) > 0
    for one in (tz_fix_steps_vs_sleep(steps_utc, sleep, "UTC"),
                tz_fix_steps_vs_bpm(steps, bpm_utc, "Local"),
                tz_fix_sleep_vs_bpm(sleep, bpm_utc, "Local")):
        assert (one == truth).mean() > 0.9


def test_days_without_data_stay_unknown():
    truth = np.full(60, 0)
    sleep, steps, bpm, steps_utc, bpm_utc = _tracks(truth)
    sleep[20:25] = 0
    steps_utc[20:25] = 0
    hat = tz_fix_steps_vs_sleep(steps_utc, sleep, "UTC")
    assert np.isnan(hat[20:25]).all()
    assert (hat[np.isfinite(hat)] == 0).all()


def test_repeated_sleep_is_not_evidence():
    truth = np.full(60, 0)
    sleep, steps, bpm, steps_utc, bpm_utc = _tracks(truth)
    sleep[20:30] = 0
    sleep[20:30, 600:900] = 2                       # the same entry every day, at the wrong time
    hat = tz_fix_steps_vs_sleep(steps_utc, sleep, "UTC")
    assert np.isnan(hat[20:30]).all()
    assert (hat[np.isfinite(hat)] == 0).all()


def test_stamp_is_kept_and_quarter_hour_zones_survive():
    truth = np.full(100, 330)
    truth[40:50] = 240
    sleep, steps, bpm, steps_utc, bpm_utc = _tracks(truth, seed=1)
    hat, _ = tz_fix(steps_utc, sleep, bpm_utc, "UTC", "Local", "UTC")
    assert (hat[:38] == 330).all() and (hat[52:] == 330).all()   # home zone +5:30 without any stamp
    assert (hat[42:48] == 240).all()
    stamp = np.full(100, np.nan)
    stamp[70] = 600                                 # a stamp the tracks disagree with still wins
    hat, _ = tz_fix(steps_utc, sleep, bpm_utc, "UTC", "Local", "UTC", tz_ref=stamp)
    assert hat[70] == 600
    only, _ = tz_fix(steps=steps_utc, steps_clock="UTC", tz_ref=stamp)
    assert only[70] == 600 and np.isnan(only[:70]).all()
