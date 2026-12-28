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


def test_sleep_episodes_merge_and_end_day():
    from mhealthdata.tz_fix import sleep_episodes
    sleep = np.zeros((3, 1440), np.uint8)
    sleep[0, 23 * 60:] = 1                  # night 1: 23:00 -> 07:00 with a 2 h break
    sleep[1, :2 * 60] = 1
    sleep[1, 4 * 60:7 * 60] = 1
    sleep[1, 11 * 60 + 1:12 * 60] = 1       # nap 4 h 1 min after waking: its own episode
    sleep[2, 1:30] = 5                      # starts one minute after midnight
    start, end, day = sleep_episodes(sleep)
    assert start.tolist() == [23 * 60, 1440 + 11 * 60 + 1, 2 * 1440 + 1]
    assert end.tolist() == [1440 + 7 * 60, 1440 + 12 * 60, 2 * 1440 + 30]
    assert day.tolist() == [1, 1, 2]
    sleep[1, 11 * 60] = 1                   # a break of exactly 4 h is still inside the episode
    start, end, day = sleep_episodes(sleep)
    assert start.tolist() == [23 * 60, 2 * 1440 + 1] and end[0] == 1440 + 12 * 60


def test_episode_penalties_lowest_at_true_offset():
    from mhealthdata.tz_fix import episode_penalties, episode_costs, OFFSETS
    days, off = 6, 120                      # local = UTC + 2 h
    sleep = np.zeros((days, 1440), np.uint8)
    steps = np.zeros((days, 1440), np.uint16)
    bpm = np.zeros((days, 1440), np.uint8)
    for d in range(1, days):
        sleep[d, 60:7 * 60] = 6             # local 01:00 - 07:00
    utc_asleep = np.roll(sleep.ravel() > 0, -off)
    flat_steps, flat_bpm = steps.ravel(), bpm.ravel()
    flat_steps[~utc_asleep] = 20
    flat_bpm[:] = np.where(utc_asleep, 55, 80)
    k = int(np.flatnonzero(OFFSETS == off)[0])
    for s, b in ((steps, None), (None, bpm), (steps, bpm)):
        p = episode_penalties(sleep, s, b, "Local")
        assert len(p["day"]) == days - 1
        assert (np.argmin(p["penalty"], 1) == k).all()
    cost, carry = episode_costs(p, days)
    assert carry.tolist() == [False] + [True] * (days - 1)
    assert (cost[0] == 0).all() and (cost[1:, k] == 0).all() and cost.max() <= 4.0
    short = sleep.copy()
    short[:, 3 * 60:] = 0                   # two-hour episodes are not used
    assert len(episode_penalties(short, steps, bpm, "Local")["day"]) == 0


def _to_utc(x, truth):
    """Move a local grid to UTC, day by day (UTC = local - truth)."""
    flat, out = x.ravel(), np.zeros(x.size, x.dtype)
    for d, shift in enumerate(truth):
        src = np.arange(d * 1440, (d + 1) * 1440)
        dst = src - shift
        ok = (dst >= 0) & (dst < flat.size)
        out[dst[ok]] = flat[src[ok]]
    return out.reshape(x.shape)


def test_auto_clocks_tell_fitbit_from_samsung_layout():
    from mhealthdata.tz_fix import (detect_clocks, steps_bpm_aligned, steps_sleep_aligned,
                                     FITBIT_CLOCKS, SAMSUNG_CLOCKS, ONE_CLOCK)
    truth = np.full(60, 180)
    truth[30:] = -300
    sleep, steps, bpm, steps_utc, bpm_utc = _tracks(truth)
    # Fitbit layout: steps and heart rate UTC, sleep local.
    aligned, share = steps_bpm_aligned(steps_utc, bpm_utc)
    assert aligned and share == 1.0
    assert detect_clocks(steps_utc, sleep, bpm_utc) == FITBIT_CLOCKS
    auto, _ = tz_fix(steps_utc, sleep, bpm_utc)
    given, _ = tz_fix(steps_utc, sleep, bpm_utc, "UTC", "Local", "UTC")
    np.testing.assert_array_equal(auto, given)
    assert (auto == truth).mean() > 0.9
    # Samsung layout: steps local, sleep and heart rate UTC.
    sleep_utc = _to_utc(sleep, truth)
    aligned, share = steps_bpm_aligned(steps, bpm_utc)
    assert not aligned and share < 0.1
    assert detect_clocks(steps, sleep_utc, bpm_utc) == SAMSUNG_CLOCKS
    auto, _ = tz_fix(steps, sleep_utc, bpm_utc)
    assert (auto == truth).mean() > 0.9
    # Steps or heart rate missing: the Fitbit layout.
    assert detect_clocks(steps, None, None) == FITBIT_CLOCKS
    assert steps_bpm_aligned(steps, np.zeros_like(bpm))[0]
    # Every track on one clock (Apple Health type): nothing to align, stamps decide.
    aligned, share = steps_sleep_aligned(steps, sleep)
    assert aligned and share == 1.0
    assert detect_clocks(steps, sleep, bpm) == ONE_CLOCK
    assert detect_clocks(steps, sleep, None) == ONE_CLOCK
    auto, _ = tz_fix(steps, sleep, bpm)
    assert np.isnan(auto).all()
    stamp = np.full(len(truth), np.nan)
    stamp[10] = 120
    auto, _ = tz_fix(steps, sleep, bpm, tz_ref=stamp)
    assert auto[10] == 120 and np.isnan(np.delete(auto, 10)).all()


def test_scattered_far_offsets_do_not_make_samsung_layout():
    from mhealthdata.tz_fix import steps_bpm_aligned, detect_clocks, FITBIT_CLOCKS, SAMSUNG_CLOCKS
    truth = np.zeros(80, int)
    for start, far in ((5, 540), (25, -600), (45, 660), (65, 480)):   # a third of the days far off
        truth[start:start + 7] = far
    sleep, steps, bpm, steps_utc, bpm_utc = _tracks(truth)
    aligned, share = steps_bpm_aligned(steps, bpm_utc)
    assert aligned and share < 0.9
    assert detect_clocks(steps, None, bpm_utc) == FITBIT_CLOCKS
    truth[:] = 180                                     # a steady offset away from zero
    truth[30:40] = 0
    sleep, steps, bpm, steps_utc, bpm_utc = _tracks(truth)
    assert not steps_bpm_aligned(steps, bpm_utc)[0]
    assert detect_clocks(steps, None, bpm_utc) == SAMSUNG_CLOCKS


def test_days_method_still_available():
    truth = np.full(60, 180)
    truth[30:] = 120
    sleep, steps, bpm, steps_utc, bpm_utc = _tracks(truth)
    for method in ("episodes", "days"):
        hat, _ = tz_fix(steps_utc, sleep, bpm_utc, "UTC", "Local", "UTC", method=method)
        assert (hat[np.isfinite(hat)] == truth[np.isfinite(hat)]).mean() > 0.9
    import pytest
    with pytest.raises(ValueError):
        tz_fix(steps_utc, sleep, bpm_utc, method="nights")


def test_short_confident_trip_kept_and_single_odd_day_dropped():
    truth = np.full(70, 180)
    truth[30:34] = -300                      # a four-day trip
    sleep, steps, bpm, steps_utc, bpm_utc = _tracks(truth, seed=2)
    hat, _ = tz_fix(steps_utc, sleep, bpm_utc, "UTC", "Local", "UTC")
    assert (hat[31:33] == -300).all()
    assert (hat[:29] == 180).all() and (hat[35:] == 180).all()
    odd = truth.copy()
    odd[50] = 600                            # one odd day is not a trip
    sleep, steps, bpm, steps_utc, bpm_utc = _tracks(odd, seed=2)
    hat, _ = tz_fix(steps_utc, sleep, bpm_utc, "UTC", "Local", "UTC")
    assert hat[50] != 600
