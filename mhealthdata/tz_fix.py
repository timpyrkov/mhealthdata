"""
Infer local-minus-UTC by lining up steps, sleep, and heart rate.

By default (``method="episodes"``) every sleep episode is moved on its own.
Sleep runs separated by up to 4 hours are one episode; episodes of 3 hours
or more are used, each on the day it ends. For every candidate offset the
episode gets a penalty, lower being a better match:

- steps (when steps are on the other clock from sleep): the share of minutes
  with steps inside the moved episode minus the share in the 6 hours before
  and after it, times 8, counting only minutes known to be worn (steps or a
  heart-rate sample; on days without heart rate every minute counts), so a
  device on the charger is not mistaken for quiet; minus 0.5 times the share
  of the hour before onset with steps, which anchors sleep to the start of a
  quiet stretch when the wake end is blurred (charging after waking);
- heart rate (when heart rate is on the other clock from sleep; Fitbit type),
  cleaned in memory: 0.1 per bpm of mean heart rate inside above the sleep
  level (0.70 of the median heart rate while walking; a minute without a
  sample counts as 0.85, awake at rest, so a gap never looks like sleep),
  0.2 per bpm of heart-rate spread inside above 5 bpm (minutes without
  samples add nothing), and minus 0.01 per bpm of fall at onset and rise
  after waking.

The cost of an offset for an episode is its penalty above the episode's
best, capped at 4; a day's cost is the sum over its episodes. An episode
with no data near it is flat and left out. Steps against heart rate (Samsung
type) fills only days that no episode speaks for.

A path with a cheap switch (1) proposes the changes of offset. Each run of
days on one offset is then kept only when it is confident against its
neighbouring offset: it wins by 4 in total, on at least 80% of its days, with
at least 3 days of evidence that fill at least half of the calendar days it
spans. Otherwise the weakest run joins its neighbour and the check repeats.
Short trips that are consistent survive; one-off jitter and scattered odd
days do not. On a day off the record's main offset, the confidence is its
win over that offset. The weights were tuned on a Fitbit and a Samsung Health
record with known locations, and checked against false shifts on 415 Fitbit
records that are already on one clock.

``method="days"`` keeps the earlier day scores, described next.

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

from mhealthdata.utils import clean_bpm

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
TRIP_SWITCH = 1.0       # >0: propose changes with this cheaper switch, then keep only confident runs
TRIP_MARGIN = 4.0       # total cost a run must win by over its neighbouring offset
TRIP_AGREE = 0.8        # share of a run's days that must favour it
TRIP_DAYS = 3           # days with evidence a run needs
TRIP_DENSITY = 0.5      # share of a run's calendar days that must carry evidence
TIE = 1e-3              # per hour from the dominant offset, per day with evidence
# Offsets off the whole hour that zones actually use (minutes), with their DST variants.
QUARTER_ZONES = (-570, -210, -150, 210, 270, 330, 345, 390, 525, 570, 630, 765, 825)
# tz_src codes that are an observation, not another alignment: record, tag, gps, export, file.
STAMP_SRC = (1, 2, 3, 4, 6)
# Share of days whose best offset between two tracks is within an hour of zero,
# needed to call the two tracks one clock (steps and heart rate also pass when
# zero is their most common offset).
ALIGNED_SHARE = 0.9
# Clocks of the three layouts: sleep apart (Fitbit type), steps apart (Samsung type),
# and every track on one clock (Apple Health and Google type: nothing to align).
FITBIT_CLOCKS = {"steps": "UTC", "sleep": "Local", "bpm": "UTC"}
SAMSUNG_CLOCKS = {"steps": "Local", "sleep": "UTC", "bpm": "UTC"}
ONE_CLOCK = {"steps": "UTC", "sleep": "UTC", "bpm": "UTC"}


def _near_zero(offset, share):
    """(aligned, share of days with an offset within an hour of zero). No days: (True, NaN)."""
    known = np.isfinite(offset)
    if not known.any():
        return True, float("nan")
    near = float(np.mean(np.abs(offset[known]) < FAR))
    return near >= share, near


def steps_bpm_aligned(steps, bpm, share=ALIGNED_SHARE):
    """Whether steps and heart rate are on one clock, and the share of days that say so.

    The steps-vs-heart-rate path is found as if they were on different clocks.
    They are on one clock when it stays within an hour of zero on at least
    ``share`` of the days with both tracks, or when zero is still its most
    common offset. Only a stable offset away from zero means a clock of its
    own: sparse heart rate (Apple Watch in the background) gives scattered far
    offsets on some days, not a steady one. A user who lives on UTC+0 most of
    the year therefore looks aligned, and then loses at most the summer hour.
    Without days that have both tracks the answer is True with a NaN share.

    Parameters
    ----------
    steps, bpm : ndarray
        Minute grids, shape (N, 1440).
    share : float
        Least share of days near zero for "aligned".

    Returns
    -------
    tuple
        (aligned, share of days with an offset within an hour of zero).
    """
    offset = tz_fix_steps_vs_bpm(steps, bpm, "Local")
    aligned, near = _near_zero(offset, share)
    if not aligned:
        values, counts = np.unique(offset[np.isfinite(offset)], return_counts=True)
        aligned = abs(values[np.argmax(counts)]) < FAR
    return aligned, near


def steps_sleep_aligned(steps, sleep, share=ALIGNED_SHARE):
    """Whether steps and sleep are on one clock, and the share of days that say so.

    Same rule as ``steps_bpm_aligned``, on the steps-vs-sleep path.

    Returns
    -------
    tuple
        (aligned, share of days with an offset within an hour of zero).
    """
    return _near_zero(tz_fix_steps_vs_sleep(steps, sleep, "UTC"), share)


def detect_clocks(steps=None, sleep=None, bpm=None, share=ALIGNED_SHARE):
    """Clock of each track, from which tracks line up at offset zero.

    - Steps line up with sleep, and with heart rate when there is heart rate:
      every track is on one clock (Apple Health and Google type). Nothing can be
      aligned, so ``tz_fix`` leaves the offset to the stamps.
    - Steps and heart rate do not line up: the Samsung layout (steps local,
      sleep and heart rate UTC).
    - Otherwise, and whenever a pair is missing: the Fitbit layout (steps and
      heart rate UTC, sleep local).

    A user who lives on UTC+0 all year looks like one clock, and loses only an
    offset of zero.

    Returns
    -------
    dict
        ``{"steps": ..., "sleep": ..., "bpm": ...}``, each ``"Local"`` or ``"UTC"``.
    """
    with_bpm = steps is not None and bpm is not None
    bpm_aligned = steps_bpm_aligned(steps, bpm, share)[0] if with_bpm else True
    if not bpm_aligned:
        return dict(SAMSUNG_CLOCKS)
    if steps is not None and sleep is not None:
        aligned, near = steps_sleep_aligned(steps, sleep, share)
        if aligned and np.isfinite(near):
            return dict(ONE_CLOCK)
    return dict(FITBIT_CLOCKS)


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


def tz_fix(steps=None, sleep=None, bpm=None, steps_clock="Auto", sleep_clock="Auto",
           bpm_clock="Auto", tz_ref=None, method="episodes"):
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
    steps_clock, sleep_clock, bpm_clock : {"Auto", "Local", "UTC"}, optional
        Clock of each grid that was passed. ``"Auto"`` (the default) takes the
        layout from ``detect_clocks``: the Samsung layout when steps and heart
        rate do not line up, one clock for every track (nothing to align, the
        stamps alone decide) when sleep lines up with them too, and the Fitbit
        layout otherwise.
    tz_ref : array_like, optional
        One stamped offset per day, in minutes. Empty days are NaN.
    method : {"episodes", "days"}, default "episodes"
        ``"episodes"``: every sleep episode of 3 hours or more is moved on its
        own and penalised (see :func:`episode_penalties`); steps against heart
        rate fills only the days without such an episode. ``"days"``: the
        earlier day scores (steps against heart rate, steps against sleep,
        sleep against heart rate) over a 3-day window.

    Returns
    -------
    tuple of ndarray
        Offset in minutes, and a confidence, one value per day. Unknown offsets are NaN.
    """
    n = _length(steps, sleep, bpm)
    parts, costs = _evidence(steps, sleep, bpm, steps_clock, sleep_clock, bpm_clock, method)
    stamp = _as_offset(tz_ref, n) if tz_ref is not None else None
    return _path(parts, stamp, n, costs)


def day_costs(steps=None, sleep=None, bpm=None, steps_clock="Auto", sleep_clock="Auto",
              bpm_clock="Auto", method="episodes"):
    """Cost of every candidate offset on every day, as ``tz_fix`` sees it (no stamps).

    Lower is better; a day's best offset costs 0 or close to it. Use it to judge a
    stretch of days against another offset: the sum of ``cost[days, other] -
    cost[days, chosen]`` is how much the evidence prefers ``chosen``.

    Parameters
    ----------
    steps, sleep, bpm, steps_clock, sleep_clock, bpm_clock, method
        As for :func:`tz_fix`.

    Returns
    -------
    tuple of ndarray
        (N, K) cost over ``OFFSETS``, and the days that carry evidence.
    """
    n = _length(steps, sleep, bpm)
    parts, costs = _evidence(steps, sleep, bpm, steps_clock, sleep_clock, bpm_clock, method)
    return _combine(parts, costs, n)


def _evidence(steps, sleep, bpm, steps_clock, sleep_clock, bpm_clock, method):
    """Day score parts and ready cost grids for the given tracks and clocks."""
    n = _length(steps, sleep, bpm)
    if "Auto" in (steps_clock, sleep_clock, bpm_clock):
        auto = detect_clocks(steps, sleep, bpm)
        steps_clock = auto["steps"] if steps_clock == "Auto" else steps_clock
        sleep_clock = auto["sleep"] if sleep_clock == "Auto" else sleep_clock
        bpm_clock = auto["bpm"] if bpm_clock == "Auto" else bpm_clock
    clocks = ("Local", "UTC")

    def apart(x, x_clock, y, y_clock):
        return x is not None and y is not None and x_clock in clocks and y_clock in clocks and x_clock != y_clock

    if method not in ("episodes", "days"):
        raise ValueError(f"method must be 'episodes' or 'days', not {method!r}")
    if method == "days":
        parts = []
        if apart(steps, steps_clock, bpm, bpm_clock):
            parts += _steps_bpm(steps, bpm, steps_clock)
        if apart(steps, steps_clock, sleep, sleep_clock):
            parts += _steps_sleep(steps, sleep, steps_clock)
        if apart(sleep, sleep_clock, bpm, bpm_clock):
            parts += _sleep_bpm(sleep, bpm, sleep_clock, HR_WEIGHT if parts else 1.0)
        return parts, []
    costs = []
    if apart(sleep, sleep_clock, steps, steps_clock) or apart(sleep, sleep_clock, bpm, bpm_clock):
        penalties = episode_penalties(
            sleep,
            steps if apart(sleep, sleep_clock, steps, steps_clock) else None,
            bpm if apart(sleep, sleep_clock, bpm, bpm_clock) else None,
            sleep_clock)
        costs.append(episode_costs(penalties, n))
    # Steps against heart rate only fills the days that no sleep episode speaks for.
    fill = _steps_bpm(steps, bpm, steps_clock) if apart(steps, steps_clock, bpm, bpm_clock) else []
    return fill, costs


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


def _path(parts, stamp, n, costs=()):
    """One offset per day for the whole record, and its confidence. Unknown days are NaN.

    ``parts`` are day score grids (see ``_cost``). ``costs`` are ready (cost, carry)
    grids, such as sleep episodes; where they carry a day, ``parts`` are left out.
    """
    cost, carry = _combine(parts, costs, n)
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
    chosen = total[np.arange(n), path]
    other = np.abs(OFFSETS[None, :] - OFFSETS[path][:, None]) >= FAR
    conf = np.where(other & np.isfinite(total), total, np.inf).min(1) - chosen
    if TRIP_SWITCH > 0:
        loose, _ = _viterbi(cost, carry, allowed, TRIP_SWITCH)
        path = _confident_segments(loose, cost, carry)
        conf = _run_margin(path, cost, carry, conf)
    hat = np.where(carry, OFFSETS[path].astype(float), np.nan)
    return hat, np.where(carry, conf, np.nan)


def _confident_segments(path, cost, carry):
    """Keep a run of days on one offset only when it is confidently better than its surroundings.

    Runs come from a path with a cheap switch. For each run the alternative is
    the neighbouring offset (the one that fits the run better when the two
    neighbours differ). The run stays when its days beat the alternative by
    TRIP_MARGIN in total, on at least TRIP_AGREE of its days with evidence,
    has at least TRIP_DAYS such days, and they fill at least TRIP_DENSITY of
    the calendar days it covers; otherwise the weakest failing run joins
    its neighbour, and the check repeats.
    """
    days = np.flatnonzero(carry)
    if len(days) < 2:
        return path
    seq = path[days].copy()
    sub = cost[days]
    while True:
        starts, ends = _runs(seq)
        if len(starts) < 2:
            break
        worst, worst_total, worst_alt = None, np.inf, None
        for i, (a, b) in enumerate(zip(starts, ends)):
            alts = []
            if i > 0:
                alts.append(seq[starts[i - 1]])
            if i < len(starts) - 1:
                alts.append(seq[starts[i + 1]])
            alt = min(alts, key=lambda j: sub[a:b, j].sum())
            ok, total = _confident(sub[a:b, alt] - sub[a:b, seq[a]], days[b - 1] - days[a] + 1)
            if not ok and total < worst_total:
                worst, worst_total, worst_alt = (a, b), total, alt
        if worst is None:
            break
        seq[worst[0]:worst[1]] = worst_alt
    out = path.copy()
    out[days] = seq
    return out


def _runs(seq):
    """Start and exclusive end of each run of equal values."""
    cut = np.flatnonzero(np.diff(seq)) + 1
    return np.concatenate([[0], cut]), np.concatenate([cut, [len(seq)]])


def _confident(margin, span=None):
    """(passes, total) for a run's per-day margins over an alternative offset.

    ``span`` is the number of calendar days the run covers; at least TRIP_DENSITY
    of them must carry evidence, so scattered days months apart are not a trip.
    """
    total = float(np.sum(margin))
    ok = total >= TRIP_MARGIN and np.mean(margin > 0) >= TRIP_AGREE and len(margin) >= TRIP_DAYS
    if span is not None:
        ok = ok and len(margin) >= TRIP_DENSITY * span
    return ok, total


def _run_margin(path, cost, carry, conf):
    """Confidence after the run filter: for a day off the record's main offset, its win over it."""
    days = np.flatnonzero(carry)
    if not len(days):
        return conf
    values, counts = np.unique(path[days], return_counts=True)
    main = values[np.argmax(counts)]
    out = conf.copy()
    off = days[path[days] != main]
    out[off] = cost[off, main] - cost[off, path[off]]
    return out


def _combine(parts, costs, n):
    """Sum ready cost grids; day score parts fill only the days they leave empty."""
    cost = np.zeros((n, len(OFFSETS)))
    carry = np.zeros(n, bool)
    for part, has in costs:
        cost += part
        carry |= has
    taken = carry.copy()
    for grid, days, scale, weight in parts:
        part, has = _cost(grid, days, scale, weight)
        has = has & ~taken
        cost[has] += part[has]
        carry |= has
    return cost, carry


def _viterbi(cost, carry, allowed, switch=None):
    """Cheapest path over the allowed offsets: day costs plus SWITCH per change.

    Returns the offset index of each day and, per day and offset, the cost of
    the cheapest path through it. Ties go to the dominant offset of the record.
    """
    switch = SWITCH if switch is None else switch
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
        stay = prev <= prev[j] + switch
        ahead[d] = step[d] + np.where(stay, prev, prev[j] + switch)
        back[d] = np.where(stay, np.arange(k), j)
    behind = np.zeros((days, k))
    for d in range(days - 2, -1, -1):
        nxt = step[d + 1] + behind[d + 1]
        behind[d] = np.minimum(nxt, nxt.min() + switch)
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


# ----------------------------------------------------------------------------
# Sleep episodes, each moved and scored on its own
# ----------------------------------------------------------------------------

EPISODE_GAP = 240       # minutes: sleep runs separated by a break this long or shorter are one episode
EPISODE_MIN = 180       # minutes: shorter episodes (naps, fragments) are not used
EPISODE_CONTEXT = 360   # minutes before and after an episode that count as awake
EPISODE_CAP = 4.0       # most one episode can cost at one offset
WORN_ONLY = True        # steps shares count only minutes known to be worn
ONSET_WEIGHT = 0.5      # reward per share of stepped minutes in the hour before falling asleep
ONSET_SPAN = 60         # minutes before onset that count for ONSET_WEIGHT
WORN_MIN = 30           # worn minutes needed inside the episode (and twice that around it)
# Penalty weights, per episode and offset (lower penalty is a better match).
STEPS_WEIGHT = 8.0      # share of minutes with steps: inside the episode minus the awake context
BPM_WEIGHT = 0.1        # per bpm of mean heart rate inside the episode above the sleep level
STD_WEIGHT = 0.2        # per bpm of heart-rate spread inside the episode above STD_FLOOR
EDGE_WEIGHT = 0.01      # per bpm of heart-rate fall at onset plus rise after waking (a reward)
STD_FLOOR = 5.0         # bpm: sleep spread is about 3, awake spread about 8 (1-hour windows)
STD_WINDOW = 60         # minutes of the rolling heart-rate spread
EDGE_SPAN = 60          # minutes compared on either side of an onset and of a wake
EDGE_SAMPLES = 20       # heart-rate samples needed on each side of an edge
SLEEP_LEVEL = 0.70      # sleep heart rate, as a share of the median heart rate while walking
NEUTRAL_LEVEL = 0.85    # level assumed for minutes without a heart-rate sample (awake at rest)


def sleep_episodes(sleep, gap=EPISODE_GAP):
    """Sleep episodes of a minute grid, on one continuous timeline.

    Every minute above 0 is sleep, awake included. Runs separated by a break
    of at most ``gap`` minutes are one episode. Each episode belongs to the
    day on which it ends.

    Parameters
    ----------
    sleep : ndarray
        Minute grid, shape (N, 1440).
    gap : int, default 240
        Longest break, in minutes, that stays inside one episode.

    Returns
    -------
    tuple of ndarray
        Start minute, exclusive end minute (both counted from the first
        minute of the grid), and the row index of the day each episode ends on.
    """
    from mhealthdata.utils import find_intervals
    grid = np.asarray(sleep)
    minutes = grid.shape[1]
    asleep = (grid > 0).ravel()
    if not asleep.any():
        empty = np.zeros(0, np.int64)
        return empty, empty.copy(), empty.copy()
    idx = np.asarray(find_intervals(asleep.astype(np.int8), tol=gap), np.int64)
    # find_intervals also bridges a short break at either end of the array: undo that
    idx[0, 0] = max(idx[0, 0], int(np.argmax(asleep)))
    idx[-1, 1] = min(idx[-1, 1], len(asleep) - int(np.argmax(asleep[::-1])))
    start, end = idx[:, 0], idx[:, 1]
    return start, end, (end - 1) // minutes


def episode_penalties(sleep, steps=None, bpm=None, sleep_clock="Local", offsets=OFFSETS):
    """Move every sleep episode on its own and give each move a penalty. Lower is better.

    The episode stays on the sleep clock. Steps and heart rate must be on the
    other clock; they are read at the episode's minutes moved by each offset
    (local = UTC + offset). Only episodes of at least ``EPISODE_MIN`` minutes
    are used. The penalty adds:

    - steps: share of minutes with steps inside the moved episode, minus the
      share in the ``EPISODE_CONTEXT`` minutes before and after it, times
      ``STEPS_WEIGHT``. The context makes it a contrast, so a person who
      steps in bed, or a device that records sleep generously, gets no pull
      to one side;
    - heart rate (cleaned in memory with :func:`mhealthdata.utils.clean_bpm`):
      the mean inside above the sleep level (0.70 of the median heart rate
      while walking; a minute without a sample counts as 0.78, between sleep
      and awake rest), the spread inside above 5 bpm (rolling 1-hour spread,
      averaged), and minus the fall at onset and the rise after waking (the
      mean of the hour outside minus the hour inside).

    Parameters
    ----------
    sleep : ndarray
        Minute grid, shape (N, 1440), on ``sleep_clock``.
    steps, bpm : ndarray, optional
        Minute grids, shape (N, 1440), on the other clock. Pass only the
        tracks that are on the other clock.
    sleep_clock : {"Local", "UTC"}, default "Local"
        Clock of ``sleep``. A positive offset means local time is ahead of UTC.
    offsets : ndarray
        Candidate offsets, minutes.

    Returns
    -------
    dict
        ``start``, ``end``, ``day`` per episode (see :func:`sleep_episodes`),
        and ``penalty``, an (E, K) array (episodes x offsets).
    """
    _clock(sleep_clock)
    start, end, day = sleep_episodes(sleep)
    keep = (end - start) >= EPISODE_MIN
    start, end, day = start[keep], end[keep], day[keep]
    offsets = np.asarray(offsets, np.int64)
    move = -offsets if sleep_clock == "Local" else offsets   # other clock = sleep clock - move
    a = start[:, None] + move[None, :]
    b = end[:, None] + move[None, :]
    n = np.asarray(sleep).size
    length = (b - a).astype(np.float64)
    penalty = np.zeros(a.shape)
    st = None
    if steps is not None:
        st = np.asarray(steps, np.float64).ravel()
        stepped = st > 0
        known = _worn(stepped, bpm, np.asarray(sleep).shape) if WORN_ONLY else np.ones(n, bool)
        walked, seen = _prefix(stepped & known), _prefix(known)
        k_in = _between(seen, a, b, n)
        k_out = _between(seen, a - EPISODE_CONTEXT, a, n) + _between(seen, b, b + EPISODE_CONTEXT, n)
        with np.errstate(invalid="ignore", divide="ignore"):
            inside = _between(walked, a, b, n) / k_in
            around = (_between(walked, a - EPISODE_CONTEXT, a, n)
                      + _between(walked, b, b + EPISODE_CONTEXT, n)) / k_out
        ok = (k_in >= WORN_MIN) & (k_out >= 2 * WORN_MIN)
        penalty += STEPS_WEIGHT * np.where(ok, inside - around, 0.0)
        if ONSET_WEIGHT > 0:
            # anchor to the start of a quiet stretch: steps in the hour before falling asleep
            k_pre = _between(seen, a - ONSET_SPAN, a, n)
            with np.errstate(invalid="ignore", divide="ignore"):
                before = _between(walked, a - ONSET_SPAN, a, n) / k_pre
            penalty -= ONSET_WEIGHT * np.where(k_pre >= ONSET_SPAN // 4, before, 0.0)
    if bpm is not None:
        raw = np.asarray(bpm, np.float64).ravel()
        rate = clean_bpm(bpm).ravel()
        seen = rate > 0
        if seen.any():
            walking = seen & (raw > 0) & (st > 0) if st is not None else np.zeros(n, bool)
            walk = np.median(rate[walking]) if walking.sum() >= 100 else np.median(rate[seen])
            total, count = _prefix(np.where(seen, rate, 0.0)), _prefix(seen)
            s_in, c_in = _between(total, a, b, n), _between(count, a, b, n)
            if NEUTRAL_LEVEL > 0:
                mean_in = (s_in + NEUTRAL_LEVEL * walk * (length - c_in)) / length
            else:   # samples only: a minute without a sample is unknown
                with np.errstate(invalid="ignore", divide="ignore"):
                    mean_in = np.where(c_in >= WORN_MIN, s_in / c_in, SLEEP_LEVEL * walk)
            penalty += BPM_WEIGHT * (mean_in - SLEEP_LEVEL * walk)
            spread = _rolling_std(rate, seen, STD_WINDOW)
            known = np.isfinite(spread)
            k = _between(_prefix(known), a, b, n)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean_spread = _between(_prefix(np.where(known, spread, 0.0)), a, b, n) / k
            mean_spread = np.where(k >= 30, mean_spread, STD_FLOOR)
            penalty += STD_WEIGHT * (np.maximum(mean_spread, STD_FLOOR) - STD_FLOOR)

            def level(x0, x1):
                c = _between(count, x0, x1, n)
                with np.errstate(invalid="ignore", divide="ignore"):
                    return np.where(c >= EDGE_SAMPLES, _between(total, x0, x1, n) / c, np.nan)
            onset = level(a - EDGE_SPAN, a) - level(a, a + EDGE_SPAN)
            wake = level(b, b + EDGE_SPAN) - level(b - EDGE_SPAN, b)
            penalty -= EDGE_WEIGHT * (np.nan_to_num(onset) + np.nan_to_num(wake))
    return {"start": start, "end": end, "day": day, "penalty": penalty}


def episode_costs(penalties, n_days):
    """Day x offset cost grid: each episode's penalty above its own best, capped, summed per day.

    An episode whose penalty is the same at every offset says nothing and is
    left out. Days without a counted episode carry no cost.

    Parameters
    ----------
    penalties : dict
        Output of :func:`episode_penalties`.
    n_days : int
        Rows of the minute grid.

    Returns
    -------
    tuple of ndarray
        (N, K) cost grid, and the days that carry a cost.
    """
    p = penalties["penalty"]
    k = p.shape[1] if p.ndim == 2 else len(OFFSETS)
    cost = np.zeros((n_days, k))
    carry = np.zeros(n_days, bool)
    if not len(p):
        return cost, carry
    rel = np.minimum(p - p.min(1, keepdims=True), EPISODE_CAP)
    useful = rel.max(1) > 1e-9
    np.add.at(cost, penalties["day"][useful], rel[useful])
    carry[penalties["day"][useful]] = True
    return cost, carry


def _worn(stepped, bpm, shape):
    """Minutes known to be worn: steps or a heart-rate sample. Days without any
    heart rate count every minute (wear cannot be told there)."""
    if bpm is None:
        return np.ones(stepped.size, bool)
    beat = np.asarray(bpm).reshape(shape) > 0
    blind = ~beat.any(1)
    return stepped | beat.ravel() | np.repeat(blind, shape[1])


def _prefix(x):
    """Cumulative sum with a leading zero."""
    return np.concatenate([[0.0], np.cumsum(np.asarray(x, np.float64))])


def _between(prefix, a, b, n):
    """Sum over [a, b) from a prefix sum, clipped to the record."""
    return prefix[np.clip(b, 0, n)] - prefix[np.clip(a, 0, n)]


def _rolling_std(rate, seen, width, min_samples=20):
    """Spread of the real samples in a centred window; NaN where there are too few."""
    n = len(rate)
    s, q, c = _prefix(np.where(seen, rate, 0.0)), _prefix(np.where(seen, rate * rate, 0.0)), _prefix(seen)
    i = np.arange(n)
    lo, hi = np.clip(i - width // 2, 0, n), np.clip(i + width // 2, 0, n)
    count = c[hi] - c[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (s[hi] - s[lo]) / count
        var = (q[hi] - q[lo]) / count - mean * mean
    return np.where(count >= min_samples, np.sqrt(np.maximum(var, 0.0)), np.nan)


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
