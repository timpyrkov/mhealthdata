"""find_intervals and fill_gaps stay identical to the previous per-gap loop."""

import numpy as np
import pytest

from mhealthdata.utils import fill_gaps, find_intervals


def _old_find_intervals(x, tol=0, nmin=None, sort=False):
    """The previous implementation, kept here as the reference."""
    assert x.ndim == 1 and not any(x < 0)
    x_ = _old_fill_gaps(x, tol)
    x_ = (x_ > 0).astype(int)
    pad = np.zeros((1))
    x_ = np.concatenate([pad, x_, pad])
    x_ = np.diff(x_)
    idx = np.arange(len(x_))
    i0 = idx[x_ == 1]
    i1 = idx[x_ == -1]
    idx = np.stack([i0, i1]).T
    if nmin is not None:
        duration = np.diff(idx, axis=-1).flatten()
        idx = idx[duration >= nmin]
    if sort:
        duration = np.diff(idx, axis=-1).flatten()
        idx = idx[np.argsort(duration)[::-1]]
    return idx


def _old_fill_gaps(x, gap=None, fill=1):
    assert x.ndim == 1 and not any(x < 0)
    x_ = np.copy(x)
    if gap is None:
        x_[~(x > 0)] = fill
    elif gap > 0:
        x__ = (np.nan_to_num(x) == 0).astype(int)
        idx = _old_find_intervals(x__)
        duration = np.diff(idx, axis=-1).flatten()
        idx = idx[duration <= gap]
        for i0, i1 in idx:
            x_[i0:i1] = fill
    return x_


def test_random_intervals_match_the_gap_loop():
    rng = np.random.default_rng(0)
    for _ in range(3000):
        n = int(rng.integers(0, 80))
        x = (rng.random(n) < rng.random()).astype(np.int8)
        if n:
            x[rng.choice(n, size=min(3, n), replace=False)] = rng.integers(2, 8, size=min(3, n))
        tol = int(rng.integers(0, 8))
        old = _old_find_intervals(x, tol=tol)
        new = find_intervals(x, tol=tol)
        assert np.array_equal(old, new)


def test_edges_nmin_and_sort():
    x = np.array([0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0], np.int8)
    for tol in (0, 1, 2, 4, 20):
        for nmin in (None, 1, 2, 3, 8):
            for sort in (False, True):
                old = _old_find_intervals(x, tol=tol, nmin=nmin, sort=sort)
                new = find_intervals(x, tol=tol, nmin=nmin, sort=sort)
                assert np.array_equal(old, new)


def test_all_zero_and_empty():
    for n, tol in ((0, 2), (3, 3), (3, 2), (1, 0), (8, 0)):
        x = np.zeros(n, np.int8)
        assert np.array_equal(_old_find_intervals(x, tol=tol), find_intervals(x, tol=tol))


def test_nan_is_a_gap():
    x = np.array([1.0, np.nan, np.nan, 2.0, 0.0, 0.0, 3.0])
    for tol in (0, 1, 2, 5):
        assert np.array_equal(_old_find_intervals(x, tol=tol), find_intervals(x, tol=tol))


def test_fill_gaps_matches_the_loop():
    rng = np.random.default_rng(1)
    x = (rng.random(5000) < 0.4).astype(np.float64)
    x[rng.choice(5000, size=40, replace=False)] = np.nan
    for gap in (None, 0, 1, 3, 10):
        old = _old_fill_gaps(x, gap=gap, fill=7)
        new = fill_gaps(x, gap=gap, fill=7)
        assert np.array_equal(old, new, equal_nan=True)
        assert new is not x


def test_long_track_matches():
    rng = np.random.default_rng(2)
    x = (rng.random(100_000) < 0.3).astype(np.uint8)
    assert np.array_equal(_old_find_intervals(x, tol=4, nmin=10), find_intervals(x, tol=4, nmin=10))
    assert np.array_equal(_old_fill_gaps(x, gap=4, fill=1), fill_gaps(x, gap=4, fill=1))


def test_rejects_negatives_and_leaves_the_input():
    x = np.array([1, 0, 2, 0, 3], np.int8)
    find_intervals(x, tol=1)
    fill_gaps(x, gap=1, fill=9)
    assert x.tolist() == [1, 0, 2, 0, 3]
    with pytest.raises(AssertionError):
        find_intervals(np.array([1, -1, 0]))
    with pytest.raises(AssertionError):
        fill_gaps(np.array([0, -2]), gap=1)


def test_clean_bpm_low_spike_and_gaps():
    from mhealthdata.utils import clean_bpm
    x = np.full(200, 60.0)
    x[10] = 30                          # too low
    x[50] = 140                         # spike
    x[100:110] = 0                      # 10-minute gap between 60 and 80
    x[110:120] = 80
    x[104] = 0
    x[95] = 200                         # an odd sample next to the gap: also a spike
    x[150:190] = 0                      # 40-minute gap: too long, stays empty
    x[:3] = 0                           # gap at the start
    y = clean_bpm(x.reshape(2, 100))
    assert y.shape == (2, 100)
    y = y.ravel()
    assert y[10] == 60 and y[50] == 60 and y[95] == 60
    assert (y[:3] == 60).all()
    assert (y[150:190] == 0).all()
    fill = y[100:110]
    assert np.all(np.diff(fill) > 0) and 60 < fill[0] < fill[-1] < 80
    np.testing.assert_allclose(fill, 60 + 20 * np.arange(1, 11) / 11)


def test_clean_bpm_edge_median_and_end_gap():
    from mhealthdata.utils import clean_bpm
    x = np.zeros(40)
    x[:10] = [70, 70, 70, 70, 70, 70, 71, 72, 73, 80]     # last sample before the gap is odd (not a spike)
    x[10:30] = 0
    y = clean_bpm(x, gap=30)
    # one side only (the record ends): constant at the median of the 5 samples before the gap
    assert (y[10:] == 72).all()
    assert (clean_bpm(np.zeros(5)) == 0).all()
