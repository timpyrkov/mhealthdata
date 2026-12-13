"""
Infer local-minus-UTC by lining up steps, sleep, and heart rate.

One track must be on local time and the other on UTC. The candidate offsets
run from UTC−12 to UTC+14 in 15-minute steps (India and Nepal fall on that
grid). For every day and every candidate offset, the UTC track is read at
local time minus the offset and compared with the local track:

- steps and heart rate: mean heart rate on minutes with steps minus on
  minutes with none (walking raises heart rate within a minute);
- steps and sleep: share of awake minutes with steps minus share of sleep
  minutes with steps (every sleep code above 0 counts as sleep, awake
  included);
- sleep and heart rate: the heart-rate change at the edges of a sleep
  episode (down across the onset, up after waking; 21-minute smooth,
  10-minute difference), and separately the overnight dip (mean heart rate
  outside sleep minus inside it), which keeps the steep change of a workout
  from passing for a sleep edge.

Each score grid becomes a cost grid. The scores are averaged over a centered
3-day window (days without a score are skipped). The cost of an offset is
how far its score is below the day's best, divided by a scale in the units of
that score, and capped at 2, so a single odd day cannot dominate. A broad
peak leaves small costs around the best offset. Only days with data of their
own carry costs. The others cost the same for every offset and never force
a choice. A sleep record that repeats the previous or the next day to the
minute is a manual or default entry, so it is not evidence for the searches
that use sleep.

``tz_fix`` adds the costs of every pairwise search whose two clocks differ.
Next to another search, sleep against heart rate counts a quarter: its edge
score is noisy and the overnight dip leans earlier (heart rate keeps falling
through the night), so it fills days the other searches cannot score but
does not steer the path on days they can.
An offset stamped on the records (a time offset, a zone tag, a GPS fix, the
export day) is an observation: the path must pass within 15 minutes of it on
that day. The searches fill the days between stamps and decide where a
change between two stamped zones falls. (The 3-day window spreads the
surrounding zone over a short trip, so the searches are not independent
evidence against a stamp there.)

One offset per day is then chosen for the whole record at once, by dynamic
programming: the sum of the day costs, plus 4 for every change of offset.
A short stay survives when its evidence outweighs the two changes it takes:
about two clear days when steps, sleep and heart rate all agree, about four
from steps and sleep alone. The settings were tuned on a Fitbit record with
known locations and on the stability of over a thousand other Fitbit records.
The path runs over whole hours, plus the record's dominant offset (the
constant offset with the lowest total cost, so a home zone such as +5:30 is
kept; only off-hour offsets that zones actually use qualify, since heart rate
lags sleep onset by a few minutes and would otherwise suggest +0:15) and any
quarter-hour offset that a stamp reports. Ties go to the dominant offset.
An offset is reported only on days with evidence of their own; other days
stay unknown.

The confidence of a day is how much the best path cost rises when that day is
forced to an offset an hour or more away, in the same cost units.

``steps_clock`` (or ``sleep_clock``) fixes the sign. ``"Local"`` means that
grid is already on local time and the other grid is UTC. ``"UTC"`` means the
opposite. In both cases a positive result is minutes by which local time is
ahead of UTC.

"""

import numpy as np

OFFSETS = np.arange(-12 * 60, 14 * 60 + 1, 15)   # minutes, local − UTC
WINDOW = 3          # days, centered mean of the day scores
FAR = 60            # minutes: another zone
STAY_TOL = 15       # minutes: a stamp matches offsets this close
MIN_MINUTES = 8     # active and resting minutes with a heart-rate sample, per day
SLEEP_MINUTES = 60  # sleep and awake minutes, per day
DIP_MINUTES = 60    # sleep and awake minutes with a heart-rate sample, per day
# Heart-rate slope at sleep onset and wake, in bpm of the smoothed difference.
EDGE_SMOOTH = 21
EDGE_STEP = 10
EDGE_GAP = 30           # minutes, a shorter wake between sleep is still one episode
EDGE_EPISODE = 120      # minutes, shorter episodes are not used as edges
EDGE_ONSET = (-15, 30)  # minutes around the start
EDGE_WAKE = (0, 40)     # minutes after the end
EDGE_MINUTES = 8
# Score units per unit of cost.
BPM_SCALE = 1.5         # bpm, steps against heart rate
SLEEP_SCALE = 0.1       # share of minutes, steps against sleep
EDGE_SCALE = 3.0        # bpm of the smoothed difference, sleep edges against heart rate
DIP_SCALE = 3.0         # bpm, overnight dip
COST_CAP = 2.0          # most one search can cost on one day
HR_WEIGHT = 0.25        # sleep against heart rate, next to another search: fills days, does not steer
SWITCH = 4.0            # cost of one change of offset
TIE = 1e-3              # per hour from the dominant offset, per day with evidence
# Offsets off the whole hour that zones actually use (minutes), with their DST variants.
QUARTER_ZONES = (-570, -210, -150, 210, 270, 330, 345, 390, 525, 570, 630, 765, 825)
# tz_src codes that are an observation, not another alignment: record, tag, gps, export, file.
STAMP_SRC = (1, 2, 3, 4, 6)


def tz_fix_steps_vs_bpm(steps, bpm, steps_clock):
    """Minutes, local − UTC, from steps and heart rate. Unknown days are NaN.

    ``steps_clock`` is ``"Local"`` or ``"UTC"`` and fixes the sign. Heart rate
    is on the other clock. Walking should land on the higher heart rates.

    Parameters
    ----------
    steps, bpm : ndarray
        Minute grids, shape (N, 1440). Heart rate is on the other clock from steps.
    steps_clock : {"Local", "UTC"}
        Clock of ``steps``. A positive result is minutes local is ahead of UTC.

    Returns
    -------
    ndarray
        One offset per day, in minutes. Unknown days are NaN.
    """
    return _path(_steps_bpm(steps, bpm, steps_clock), None, len(steps))[0]


def tz_fix_steps_vs_sleep(steps, sleep, steps_clock):
    """Minutes, local − UTC, from steps and sleep. Unknown days are NaN.

    Every code above 0 counts as sleep, awake included. The best offset leaves
    the fewest stepped minutes inside that block and the most outside it.
    ``steps_clock`` fixes the sign. Sleep is on the other clock.

    Parameters
    ----------
    steps, sleep : ndarray
        Minute grids, shape (N, 1440). Sleep is on the other clock from steps.
    steps_clock : {"Local", "UTC"}
        Clock of ``steps``. A positive result is minutes local is ahead of UTC.

    Returns
    -------
    ndarray
        One offset per day, in minutes. Unknown days are NaN.
    """
    return _path(_steps_sleep(steps, sleep, steps_clock), None, len(steps))[0]


def tz_fix_sleep_vs_bpm(sleep, bpm, sleep_clock):
    """Minutes, local − UTC, from sleep and heart rate. Unknown days are NaN.

    Every code above 0 counts as sleep, awake included. Gaps of half an hour
    or less stay inside one episode, and an episode shorter than two hours is
    left out. Heart rate is smoothed over 21 minutes and the score is its
    10-minute change: down across the start (from 15 minutes before to 30
    after) and up across the first 40 minutes after the end.

    The overnight dip (lower heart rate inside sleep than outside it) is a
    second score on the same days, so a steep change from a workout does not
    pass for a sleep edge. ``sleep_clock`` fixes the sign. Heart rate is on the
    other clock.

    Parameters
    ----------
    sleep, bpm : ndarray
        Minute grids, shape (N, 1440). Heart rate is on the other clock from sleep.
    sleep_clock : {"Local", "UTC"}
        Clock of ``sleep``. A positive result is minutes local is ahead of UTC.

    Returns
    -------
    ndarray
        One offset per day, in minutes. Unknown days are NaN.
    """
    return _path(_sleep_bpm(sleep, bpm, sleep_clock), None, len(sleep))[0]


def tz_fix(steps=None, sleep=None, bpm=None, steps_clock=None, sleep_clock=None,
           bpm_clock=None, tz_ref=None):
    """Minutes local − UTC, and a confidence for each day.

    Every pairwise search whose clocks differ adds its cost grid, and one
    path of offsets is chosen for the whole record (see the module notes).

    ``tz_ref`` is one offset per day taken from the records: a stamped time
    offset, a zone tag, a GPS fix, or the export day. Empty days are NaN.
    A stamped day keeps its stamp; the searches fill the other days.

    Parameters
    ----------
    steps, sleep, bpm : ndarray, optional
        Minute grids, shape (N, 1440). Pass the pair whose clocks differ.
    steps_clock, sleep_clock, bpm_clock : {"Local", "UTC"}, optional
        Clock of each grid that was passed.
    tz_ref : array_like, optional
        One stamped offset per day, in minutes. Empty days are NaN.

    Returns
    -------
    tuple of ndarray
        Offset in minutes, and a confidence, one value per day. Unknown offsets are NaN.
    """
    n = _length(steps, sleep, bpm)
    clocks = ("Local", "UTC")
    parts = []
    if (steps is not None and bpm is not None and steps_clock in clocks
            and bpm_clock in clocks and bpm_clock != steps_clock):
        parts += _steps_bpm(steps, bpm, steps_clock)
    if (steps is not None and sleep is not None and steps_clock in clocks
            and sleep_clock in clocks and sleep_clock != steps_clock):
        parts += _steps_sleep(steps, sleep, steps_clock)
    if (sleep is not None and bpm is not None and sleep_clock in clocks
            and bpm_clock in clocks and sleep_clock != bpm_clock):
        parts += _sleep_bpm(sleep, bpm, sleep_clock, HR_WEIGHT if parts else 1.0)
    stamp = _as_offset(tz_ref, n) if tz_ref is not None else None
    return _path(parts, stamp, n)


def _steps_bpm(steps, bpm, steps_clock):
    """Cost parts of steps against heart rate: (score grid, days with data, scale, weight)."""
    _clock(steps_clock)
    grid = _separation(steps, bpm, steps_clock == "Local", OFFSETS, MIN_MINUTES, True, True)
    return [(grid, _both(steps, bpm), BPM_SCALE, 1.0)]


def _steps_sleep(steps, sleep, steps_clock):
    """Cost parts of steps against sleep."""
    _clock(steps_clock)
    asleep = np.asarray(sleep) > 0
    walked = (np.asarray(steps) > 0).astype(np.float32)
    # Sleep is local when steps are UTC, and UTC when steps are local.
    grid = _separation(asleep, walked, steps_clock == "UTC", OFFSETS, SLEEP_MINUTES, False, False)
    return [(grid, _both(steps, sleep) & ~_repeated(sleep), SLEEP_SCALE, 1.0)]


def _sleep_bpm(sleep, bpm, sleep_clock, weight=1.0):
    """Cost parts of sleep against heart rate: the edges, and the overnight dip."""
    _clock(sleep_clock)
    local = sleep_clock == "Local"
    on, wake = _sleep_edges(sleep)
    edge = _edge_scores(on, wake, _heart_slope(bpm), local, OFFSETS)
    dip = _separation(sleep, bpm, local, OFFSETS, DIP_MINUTES, True, False)
    days = _both(sleep, bpm) & ~_repeated(sleep)
    return [(edge, days, EDGE_SCALE, weight), (dip, days, DIP_SCALE, weight)]


def _both(a, b):
    """Days on which both grids have a value above zero."""
    return (np.asarray(a) > 0).any(1) & (np.asarray(b) > 0).any(1)


def _repeated(sleep):
    """Days whose sleep record repeats the previous or the next day to the minute."""
    asleep = np.asarray(sleep) > 0
    has = asleep.any(1)
    same = (asleep[1:] == asleep[:-1]).all(1) & has[1:] & has[:-1]
    out = np.zeros(len(asleep), bool)
    out[1:] |= same
    out[:-1] |= same
    return out


def _cost(grid, days, scale, weight=1.0):
    """(N, K) cost of each offset per day, and the days that carry one."""
    grid = np.array(grid, float, copy=True)
    finite = np.isfinite(grid)
    flat = ~(np.where(finite, grid, -np.inf).max(0) > np.where(finite, grid, np.inf).min(0))
    grid[:, flat] = np.nan                       # a flat day says nothing about the offset
    scored = _window(grid, WINDOW)
    finite = np.isfinite(scored)
    best = np.where(finite, scored, -np.inf).max(0)
    worst = np.where(finite, scored, np.inf).min(0)
    carry = days & (best > worst)
    cost = np.zeros((grid.shape[1], len(OFFSETS)))
    with np.errstate(invalid="ignore"):
        part = np.minimum((best[None, :] - scored) / scale, COST_CAP)
    part = np.where(np.isfinite(part), part, COST_CAP)
    cost[carry] = weight * part[:, carry].T
    return cost, carry


def _path(parts, stamp, n):
    """One offset per day for the whole record, and its confidence. Unknown days are NaN."""
    cost = np.zeros((n, len(OFFSETS)))
    carry = np.zeros(n, bool)
    for grid, days, scale, weight in parts:
        part, has = _cost(grid, days, scale, weight)
        cost += part
        carry |= has
    allowed = (OFFSETS % 60) == 0
    if stamp is not None and np.isfinite(stamp).any():
        seen = np.isfinite(stamp)
        ref = np.where(seen, stamp, 0.0)
        gap = np.abs(OFFSETS[None, :] - ref[:, None])
        # Within 15 minutes of the stamp, the stamp itself is cheapest. Further away is not allowed.
        cost += np.where(seen[:, None], np.where(gap <= STAY_TOL, 0.01 * gap / STAY_TOL, np.inf), 0.0)
        carry |= seen
        nearest = np.abs(OFFSETS[None, :] - ref[seen][:, None]).argmin(1)
        allowed[nearest] = True
    if not carry.any():
        blank = np.full(n, np.nan)
        return blank, blank.copy()
    home = allowed | np.isin(OFFSETS, QUARTER_ZONES)                 # a home zone such as +5:30
    allowed[int(np.argmin(np.where(home, cost[carry].sum(0), np.inf) + 1e-9 * np.abs(OFFSETS)))] = True
    path, total = _viterbi(cost, carry, allowed)
    hat = np.where(carry, OFFSETS[path].astype(float), np.nan)
    chosen = total[np.arange(n), path]
    other = np.abs(OFFSETS[None, :] - OFFSETS[path][:, None]) >= FAR
    conf = np.where(other & np.isfinite(total), total, np.inf).min(1) - chosen
    return hat, np.where(carry, conf, np.nan)


def _viterbi(cost, carry, allowed):
    """Cheapest path over the allowed offsets: day costs plus SWITCH per change.

    Returns the offset index of each day and, per day and offset, the cost of
    the cheapest path through it. Ties go to the dominant offset of the record.
    """
    days, k = cost.shape
    total = np.where(allowed, cost[carry].sum(0), np.inf)
    ref = int(np.argmin(total + 1e-9 * np.abs(OFFSETS)))
    tie = TIE * np.abs(OFFSETS - OFFSETS[ref]) / 60.0
    step = np.where(allowed[None, :], cost + np.where(carry[:, None], tie[None, :], 0.0), np.inf)
    ahead = np.empty((days, k))
    back = np.zeros((days, k), np.int32)
    ahead[0] = step[0]
    for d in range(1, days):
        prev = ahead[d - 1]
        j = int(np.argmin(prev))
        stay = prev <= prev[j] + SWITCH
        ahead[d] = step[d] + np.where(stay, prev, prev[j] + SWITCH)
        back[d] = np.where(stay, np.arange(k), j)
    behind = np.zeros((days, k))
    for d in range(days - 2, -1, -1):
        nxt = step[d + 1] + behind[d + 1]
        behind[d] = np.minimum(nxt, nxt.min() + SWITCH)
    path = np.empty(days, np.int32)
    path[-1] = int(np.argmin(ahead[-1]))
    for d in range(days - 1, 0, -1):
        path[d - 1] = back[d, path[d]]
    return path, ahead + behind


def _length(*arrays):
    """Length of the first array that was passed, or raise when none was."""
    for array in arrays:
        if array is not None:
            return len(array)
    raise ValueError("tz_fix needs steps, sleep, or heart rate")


def timestamp_offsets(tz, tz_src):
    """Offsets that were observed on the record. Alignments and guesses are left out.

    Parameters
    ----------
    tz, tz_src : ndarray
        Daily offset and the code that says where it came from.

    Returns
    -------
    ndarray
        Those offsets as floats. Alignments, guesses, and unknown days are NaN.
    """
    offset = np.asarray(tz, float).copy()
    src = np.asarray(tz_src)
    offset[~np.isin(src, STAMP_SRC)] = np.nan
    offset[np.asarray(tz) == -1] = np.nan
    return offset


def _as_offset(tz_ref, n):
    """``tz_ref`` as one float per day. NaN marks a day with no stamp."""
    ref = np.asarray(tz_ref, float)
    if ref.shape != (n,):
        raise ValueError("tz_ref must have one value per day")
    return ref


def _clock(name):
    """Require the clock name to be ``Local`` or ``UTC``."""
    if name not in ("Local", "UTC"):
        raise ValueError(f"clock must be 'Local' or 'UTC', got {name!r}")


def _heart_slope(bpm):
    """Change over the previous 10 minutes of a 21-minute mean. Missing beats stay missing."""
    rate = np.asarray(bpm, np.float32).ravel()
    rate = np.where(rate > 0, rate, np.nan)
    valid = np.isfinite(rate)
    filled = np.where(valid, rate, 0)
    kernel = np.ones(EDGE_SMOOTH)
    total = np.convolve(filled, kernel, "same")
    count = np.convolve(valid.astype(np.float64), kernel, "same")
    smooth = np.full(rate.shape, np.nan, np.float32)
    enough = count >= max(3, EDGE_SMOOTH / 3)
    smooth[enough] = (total[enough] / count[enough]).astype(np.float32)
    slope = np.full(rate.shape, np.nan, np.float32)
    slope[EDGE_STEP:] = smooth[EDGE_STEP:] - smooth[:-EDGE_STEP]
    return slope


def _sleep_edges(sleep):
    """Onset and wake minutes of episodes that last at least two hours."""
    asleep = (np.asarray(sleep) > 0).ravel().astype(np.uint8)
    def bounds(mask):
        """Start and exclusive end of each run of ones."""
        delta = np.diff(np.concatenate([[0], mask, [0]]).astype(np.int8))
        starts, ends = np.where(delta == 1)[0], np.where(delta == -1)[0]
        if len(ends) and len(starts) and ends[0] < starts[0]:
            ends = ends[1:]
        keep = min(len(starts), len(ends))
        return starts[:keep], ends[:keep]
    starts, ends = bounds(asleep)
    for i in range(len(starts) - 1):
        gap = starts[i + 1] - ends[i]
        if 0 < gap <= EDGE_GAP:
            asleep[ends[i]:starts[i + 1]] = 1
    starts, ends = bounds(asleep)
    long = (ends - starts) >= EDGE_EPISODE
    starts, ends = starts[long], ends[long]
    onset = np.zeros(asleep.shape, np.bool_)
    wake = np.zeros(asleep.shape, np.bool_)
    last = len(asleep)
    for begin, end in zip(starts, ends):
        lo, hi = max(0, begin + EDGE_ONSET[0]), min(last, begin + EDGE_ONSET[1])
        onset[lo:hi] = True
        lo, hi = max(0, end + EDGE_WAKE[0]), min(last, end + EDGE_WAKE[1])
        wake[lo:hi] = True
    minutes = np.asarray(sleep).shape[1]
    return onset.reshape(-1, minutes), wake.reshape(-1, minutes)


def _edge_scores(onset, wake, slope, mask_is_local, offsets):
    """Mean downward slope at onset plus upward slope at wake, per day and offset."""
    days, minutes = onset.shape
    n = days * minutes
    pad = 16 * 60
    # The local series stays. The UTC series is read at local_time − offset.
    if mask_is_local:
        moving = slope
    else:
        moving = np.where(onset.ravel(), -1.0, np.where(wake.ravel(), 1.0, 0.0)).astype(np.float32)
    padded = np.full(n + 2 * pad, np.nan, np.float32)
    padded[pad:pad + n] = np.asarray(moving, np.float32)
    index = np.arange(n)
    out = np.full((len(offsets), days), np.nan, np.float32)
    for k, offset in enumerate(offsets):
        shifted = padded[index - int(offset) + pad].reshape(days, minutes)
        if mask_is_local:
            local, on, wk = shifted, onset, wake
        else:
            local = np.asarray(slope, np.float32).reshape(days, minutes)
            on, wk = shifted < 0, shifted > 0
        finite = np.isfinite(local)
        total = np.zeros(days)
        count = np.zeros(days)
        for mask, sign in ((on, -1.0), (wk, 1.0)):
            chosen = mask & finite
            seen = chosen.sum(1)
            enough = seen >= EDGE_MINUTES
            total[enough] += (sign * np.where(chosen, local, 0).sum(1))[enough]
            count[enough] += seen[enough]
        good = count >= EDGE_MINUTES
        out[k, good] = (total[good] / count[good]).astype(np.float32)
    return out


def _separation(mask, rate, mask_is_local, offsets, min_minutes, zero_missing, higher_on_mask):
    """Per day and offset, on the local grid.

    The local series stays put. The UTC series is read at ``local_time - offset``,
    so a positive offset means local time is ahead of UTC. ``mask > 0`` marks the
    minutes of interest (steps, or sleep). A zero rate is "no sample" when
    ``zero_missing`` is set, and a real zero otherwise. The score is higher when
    the rate sits on the mask, or off it, according to ``higher_on_mask``.
    """
    mask = np.asarray(mask) > 0
    rate = np.asarray(rate, np.float32)
    if zero_missing:
        rate = np.where(rate > 0, rate, np.nan)
    days, minutes = mask.shape
    n = days * minutes
    pad = 16 * 60
    moving = rate if mask_is_local else mask.astype(np.float32)
    padded = np.full(n + 2 * pad, np.nan, np.float32)
    padded[pad:pad + n] = np.asarray(moving, np.float32).ravel()
    index = np.arange(n)
    out = np.full((len(offsets), days), np.nan, np.float32)
    for k, offset in enumerate(offsets):
        shifted = padded[index - int(offset) + pad].reshape(days, minutes)
        if mask_is_local:
            known = np.isfinite(shifted)
            on = known & mask
            off = known & ~mask
            values = shifted
        else:
            known = np.isfinite(shifted) & np.isfinite(rate)
            on = known & (shifted > 0)
            off = known & (shifted == 0)
            values = rate
        filled = np.where(np.isfinite(values), values, 0)
        n_on, n_off = on.sum(1), off.sum(1)
        ok = (n_on >= min_minutes) & (n_off >= min_minutes)
        sum_on = (filled * on).sum(1)
        sum_off = (filled * off).sum(1)
        gap = np.full(days, np.nan, np.float32)
        if higher_on_mask:
            gap[ok] = sum_on[ok] / n_on[ok] - sum_off[ok] / n_off[ok]
        else:
            gap[ok] = sum_off[ok] / n_off[ok] - sum_on[ok] / n_on[ok]
        out[k] = gap
    return out


def _window(scored, width, side="center"):
    """Mean of each day's score over ``width`` days. Empty days contribute nothing.

    ``center`` looks both ways. ``trail`` ends today and does not use later days.
    """
    if width <= 1:
        return scored
    total = np.cumsum(np.where(np.isfinite(scored), scored, 0), axis=1)
    count = np.cumsum(np.isfinite(scored), axis=1)
    out = np.full_like(scored, np.nan)
    n = scored.shape[1]
    half = width // 2
    for i in range(n):
        if side == "trail":
            a, b = max(0, i - (width - 1)), i
        else:
            a, b = max(0, i - half), min(n - 1, i + half)
        summed = total[:, b] - (total[:, a - 1] if a else 0)
        seen = count[:, b] - (count[:, a - 1] if a else 0)
        ok = seen > 0
        out[ok, i] = summed[ok] / seen[ok]
    return out
