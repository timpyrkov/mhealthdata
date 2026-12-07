"""
Infer local-minus-UTC by lining up steps, sleep, and heart rate.

One track must be on local time and the other on UTC. Walking raises heart
rate within a minute, so the offset that puts stepped minutes onto the higher
heart rates is the time zone. Heart rate is compared minute by minute. The
candidate offsets run from UTC−12 to UTC+14, and 15 minutes is only the
spacing of that grid (India and Nepal fall on it).

Each day is scored from a centered 5-day window:

    score(offset) = mean heart rate on minutes with steps
                    − mean heart rate on minutes with none

The search is coarse, then fine. The best whole hour is chosen first. The
15-minute steps are then tried only inside that hour (plus or minus 60
minutes). A day is a candidate when that score is at least 3 bpm and beats
every offset an hour or more away by at least 1.5 bpm.

A candidate becomes a zone only when it persists. Consecutive days within 15
minutes of the run's own median are one stay. A stay is kept when it lasts at
least 3 days, or when it is shorter but the contrast is at least 8 bpm and the
margin at least 4 bpm (a short trip the day itself is sure about). Other days
stay unknown. The stay is reported as its median offset, so a one-bin wobble
does not move the zone.

Sparse heart-rate days leave a flat peak, and the 15-minute step then hops
between neighboring hours for a few days at a time. A wider pass removes that
hop, and it uses only days up to today so a change cannot be reported before
it has happened. The best whole hour of the trailing 15 days is held until a
different hour has led for 7 days. The change is then dated on the first of
those days where a trailing 5-day window already showed the new hour, and no
more than 14 days before the confirmation. A called day within an hour of
that hour takes it. A day further away keeps its own call, and a day with no
call stays unknown.

``steps_clock`` fixes the sign. ``"Local"`` means the steps grid is already on
local time and the other grid is UTC. ``"UTC"`` means the opposite. In both
cases a positive result is minutes by which local time is ahead of UTC.

``tz_fix_steps_vs_sleep`` treats every sleep code above 0 as sleep, awake
included, and chooses the offset that moves steps out of that block.

``tz_fix_sleep_vs_bpm`` uses the heart-rate change at the edges of a sleep
episode. The rate falls across sleep onset and rises after waking. A
21-minute smooth, then a 10-minute difference, puts that slope on the onset
and on the wake. The overnight dip (lower heart rate inside sleep than
outside it) has to choose an offset within two hours of those edges, which
drops a steep change that belongs to a workout.

``tz_fix`` runs every pairwise search whose two clocks differ, and keeps a
confidence with each day: the margin of that search divided by the margin it
had to clear. Days where the searches land within an hour pool that
confidence and keep the sharper offset. A disagreement keeps the more
confident one. Offsets stamped on the records (a time offset, a zone tag, a
GPS fix, the export day) join the same vote with a fixed confidence. One
search does not displace a stamp. Two searches that agree with each other
displace it when, together, they are at least one and a half times as sure.

"""

import numpy as np

OFFSETS = np.arange(-12 * 60, 14 * 60 + 1, 15)   # minutes, local − UTC
WINDOW = 5          # days, centered
COARSE = 60         # first pass: whole hours only
REFINE = 60         # then search this far from the winning hour
MIN_MINUTES = 8     # active and resting minutes with a heart-rate sample, per day
MIN_CONTRAST = 3.0  # bpm, best active−rest gap
MIN_MARGIN = 1.5    # bpm, best minus the best offset >= 60 min away
FAR = 60            # minutes
MIN_STAY = 3        # days a new zone must last
STAY_TOL = 15       # minutes of wobble still counted as the same stay
SHORT_CONTRAST = 8.0  # bpm, a shorter stay may pass when the day is this sure
SHORT_MARGIN = 4.0
WIDE = 15           # trailing days for the confirmed whole hour
HOLD = 7            # days a new hour must lead before the change is accepted
ANCHOR = 5          # trailing days that date the onset of that change
LOOKBACK = 14       # days the onset may sit before the confirmation
# Sleep overlap is a fraction of minutes, not a heart-rate gap.
SLEEP_MINUTES = 60
SLEEP_CONTRAST = 0.05
SLEEP_MARGIN = 0.02
SLEEP_SHORT_CONTRAST = 0.10
SLEEP_SHORT_MARGIN = 0.04
SLEEP_BACK = 4          # days a confirmed sleep change may be pulled back
SPIKE = 120             # minutes, a one-day jump this far from both neighbors is dropped
# Heart-rate slope at sleep onset and wake, in bpm of the smoothed difference.
EDGE_SMOOTH = 21
EDGE_STEP = 10
EDGE_GAP = 30           # minutes, a shorter wake between sleep is still one episode
EDGE_EPISODE = 120      # minutes, shorter episodes are not used as edges
EDGE_ONSET = (-15, 30)  # minutes around the start
EDGE_WAKE = (0, 40)     # minutes after the end
EDGE_MINUTES = 8
EDGE_CONTRAST = 1.5
EDGE_MARGIN = 0.75
EDGE_SHORT_CONTRAST = 4.0
EDGE_SHORT_MARGIN = 2.0
EDGE_AGREE = 120        # minutes, the slope and the overnight dip must land this close
DIP_MINUTES = 60
# A timestamp on the record, in the same units as margin / gate.
STAMP_CONF = 4.0
# Two searches displace a stamp only when their pooled confidence clears this multiple of the stamp.
STAMP_BEAT = 1.5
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
    hat, _ = _pair_steps_bpm(steps, bpm, steps_clock)
    return hat


def tz_fix_steps_vs_sleep(steps, sleep, steps_clock):
    """Minutes, local − UTC, from steps and sleep. Unknown days are NaN.

    Every code above 0 counts as sleep, awake included. The offset is the one
    that leaves the fewest stepped minutes inside that block and the most
    outside it. ``steps_clock`` fixes the sign. Sleep is on the other clock.

    After a change is accepted, it is pulled back through at most four days
    that already choose the new hour on their own and are still on the old
    one. A one-day spike more than two hours from both neighbors is removed.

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
    hat, _ = _pair_steps_sleep(steps, sleep, steps_clock)
    return hat


def tz_fix_sleep_vs_bpm(sleep, bpm, sleep_clock):
    """Minutes, local − UTC, from sleep and heart rate. Unknown days are NaN.

    Every code above 0 counts as sleep, awake included. Gaps of half an hour
    or less stay inside one episode, and an episode shorter than two hours is
    left out. Heart rate is smoothed over 21 minutes and the score is its
    10-minute change: down across the start (from 15 minutes before to 30
    after) and up across the first 40 minutes after the end.

    The same offset also has to put the lower heart rates inside sleep and
    the higher ones outside it, within two hours of the edges. ``sleep_clock``
    fixes the sign. Heart rate is on the other clock.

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
    hat, _ = _pair_sleep_bpm(sleep, bpm, sleep_clock)
    return hat


def tz_fix(steps=None, sleep=None, bpm=None, steps_clock=None, sleep_clock=None,
           bpm_clock=None, tz_ref=None):
    """Minutes local − UTC, and a confidence for each day.

    Every pairwise search whose clocks differ is run. Its confidence is the
    margin divided by the margin that search requires, so the three scores
    share a scale. Searches that land within an hour pool their confidence.
    A disagreement keeps the more confident offset.

    ``tz_ref`` is one offset per day taken from the records: a stamped time
    offset, a zone tag, a GPS fix, or the export day. Empty days are NaN.
    A stamp joins the vote with a fixed confidence. A single search does not
    displace it. Two searches that agree with each other can, when their
    pooled confidence is at least one and a half times the stamp.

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
    searches = []
    if (steps is not None and bpm is not None
            and steps_clock in ("Local", "UTC") and bpm_clock in ("Local", "UTC")
            and bpm_clock != steps_clock):
        searches.append(_pair_steps_bpm(steps, bpm, steps_clock))
    if (steps is not None and sleep is not None
            and steps_clock in ("Local", "UTC") and sleep_clock in ("Local", "UTC")
            and sleep_clock != steps_clock):
        searches.append(_pair_steps_sleep(steps, sleep, steps_clock))
    if (sleep is not None and bpm is not None
            and sleep_clock in ("Local", "UTC") and bpm_clock in ("Local", "UTC")
            and sleep_clock != bpm_clock):
        searches.append(_pair_sleep_bpm(sleep, bpm, sleep_clock))
    stamp = _as_offset(tz_ref, n) if tz_ref is not None else None
    if not searches and stamp is None:
        blank = np.full(n, np.nan)
        return blank, blank.copy()
    return _fuse(searches, stamp)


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


def _pair_steps_bpm(steps, bpm, steps_clock):
    """Steps against heart rate. Returns the offset and its confidence."""
    _clock(steps_clock)
    daily = _separation(steps, bpm, steps_clock == "Local", OFFSETS,
                        MIN_MINUTES, True, True)
    hat, margin = _from_scores(daily, MIN_CONTRAST, MIN_MARGIN, SHORT_CONTRAST, SHORT_MARGIN)
    return hat, margin / MIN_MARGIN


def _pair_steps_sleep(steps, sleep, steps_clock):
    """Steps against sleep. Returns the offset and its confidence."""
    _clock(steps_clock)
    asleep = np.asarray(sleep) > 0
    walked = (np.asarray(steps) > 0).astype(np.float32)
    # Sleep is local when steps are UTC, and UTC when steps are local.
    if steps_clock == "UTC":
        daily = _separation(asleep, walked, True, OFFSETS, SLEEP_MINUTES, False, False)
    else:
        daily = _separation(asleep, walked, False, OFFSETS, SLEEP_MINUTES, False, False)
    hat, margin = _from_scores(daily, SLEEP_CONTRAST, SLEEP_MARGIN,
                               SLEEP_SHORT_CONTRAST, SLEEP_SHORT_MARGIN)
    before = hat.copy()
    vote, vote_margin = _day_vote(daily)
    hat = _backdate(hat, vote, vote_margin, SLEEP_MARGIN, SLEEP_BACK)
    hat = _drop_spikes(hat)
    # A one-day spike was sure about the wrong offset. Drop that confidence.
    margin = np.where(np.abs(before - hat) > SPIKE, np.nan, margin)
    margin = np.where(np.isfinite(hat), margin, np.nan)
    return hat, margin / SLEEP_MARGIN


def _pair_sleep_bpm(sleep, bpm, sleep_clock):
    """Sleep against heart rate. Returns the offset and its confidence."""
    _clock(sleep_clock)
    local = sleep_clock == "Local"
    on, wake = _sleep_edges(sleep)
    slope = _heart_slope(bpm)
    edge = _edge_scores(on, wake, slope, local, OFFSETS)
    dip = _separation(sleep, bpm, local, OFFSETS, DIP_MINUTES, True, False)
    hat, margin = _from_edge(edge, dip)
    return hat, margin / EDGE_MARGIN


def _as_offset(tz_ref, n):
    """``tz_ref`` as one float per day. NaN marks a day with no stamp."""
    ref = np.asarray(tz_ref, float)
    if ref.shape != (n,):
        raise ValueError("tz_ref must have one value per day")
    return ref


def _fuse(searches, stamp):
    """Pick one offset per day. Confidence adds up inside an hour-wide cluster."""
    n = len(searches[0][0]) if searches else len(stamp)
    hat = np.full(n, np.nan)
    conf = np.full(n, np.nan)
    for i in range(n):
        votes = []
        for offset, score in searches:
            if not np.isfinite(offset[i]):
                continue
            certainty = score[i] if np.isfinite(score[i]) and score[i] > 0 else 1.0
            votes.append((float(offset[i]), float(certainty), False))
        if stamp is not None and np.isfinite(stamp[i]):
            votes.append((float(stamp[i]), STAMP_CONF, True))
        if not votes:
            continue
        clusters = []
        order = sorted(range(len(votes)), key=lambda k: (votes[k][1], votes[k][2]), reverse=True)
        for k in order:
            offset, certainty, is_stamp = votes[k]
            placed = False
            for cluster in clusters:
                if abs(offset - cluster["anchor"]) <= FAR:
                    cluster["conf"] += certainty
                    if is_stamp:
                        cluster["stamp"] = offset
                    else:
                        cluster["n_search"] += 1
                    placed = True
                    break
            if placed:
                continue
            clusters.append({
                "anchor": offset,
                "conf": certainty,
                "n_search": 0 if is_stamp else 1,
                "stamp": offset if is_stamp else None,
            })
        winner = max(clusters, key=lambda cluster: cluster["conf"])
        stamped = [cluster for cluster in clusters if cluster["stamp"] is not None]
        if stamped and winner["stamp"] is None:
            stamp_cluster = max(stamped, key=lambda cluster: cluster["conf"])
            lone = winner["n_search"] < 2
            barely = winner["conf"] < stamp_cluster["conf"] * STAMP_BEAT
            if lone or barely:
                winner = stamp_cluster
        hat[i] = winner["stamp"] if winner["stamp"] is not None else winner["anchor"]
        conf[i] = winner["conf"]
    return hat, conf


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


def _from_edge(edge, dip):
    """Same timing as the other searches. A day whose slope and dip disagree is dropped."""
    hat, best, margin = _choose(_window(edge, WINDOW))
    dip_hat, dip_best, _ = _choose(_window(dip, WINDOW))
    agrees = (np.isfinite(hat) & np.isfinite(dip_hat) & np.isfinite(dip_best)
              & (np.abs(hat - dip_hat) <= EDGE_AGREE) & (dip_best > 0))
    hat = np.where(agrees, hat, np.nan)
    keep = (best >= EDGE_CONTRAST) & (margin >= EDGE_MARGIN)
    hat = np.where(keep, hat, np.nan)
    margin = np.where(keep, margin, np.nan)
    hat = _persist(hat, best, margin, EDGE_SHORT_CONTRAST, EDGE_SHORT_MARGIN)
    held = _hold(_hour(_window(edge, WIDE, "trail")), HOLD)
    onset = _hour(_window(edge, ANCHOR, "trail"))
    hat = _settle(hat, _anchor(held, onset, LOOKBACK))
    margin = np.where(np.isfinite(hat), margin, np.nan)
    return hat, margin


def _from_scores(daily, min_contrast, min_margin, short_contrast, short_margin):
    """Turn a score grid into one offset per day. The timing uses past days only."""
    hat, best, margin = _choose(_window(daily, WINDOW))
    keep = (best >= min_contrast) & (margin >= min_margin)
    hat = hat.copy()
    margin = margin.copy()
    hat[~keep] = np.nan
    margin[~keep] = np.nan
    hat = _persist(hat, best, margin, short_contrast, short_margin)
    held = _hold(_hour(_window(daily, WIDE, "trail")), HOLD)
    onset = _hour(_window(daily, ANCHOR, "trail"))
    hat = _settle(hat, _anchor(held, onset, LOOKBACK))
    margin = np.where(np.isfinite(hat), margin, np.nan)
    return hat, margin


def _choose(scored):
    """Best hour, then the best 15-minute step within an hour of it."""
    hat = np.full(scored.shape[1], np.nan)
    best = np.full(scored.shape[1], np.nan)
    margin = np.full(scored.shape[1], np.nan)
    hours = (OFFSETS % COARSE) == 0
    for i in range(scored.shape[1]):
        column = scored[:, i]
        if not np.isfinite(column[hours]).any():
            continue
        hour = int(np.nanargmax(np.where(hours, column, -np.inf)))
        near = np.abs(OFFSETS - OFFSETS[hour]) <= REFINE
        j = int(np.nanargmax(np.where(near, column, -np.inf)))
        far = np.abs(OFFSETS - OFFSETS[j]) >= FAR
        rival = np.nanmax(column[far]) if np.isfinite(column[far]).any() else -np.inf
        hat[i] = OFFSETS[j]
        best[i] = column[j]
        margin[i] = column[j] - rival
    return hat, best, margin


def _persist(hat, best, margin, short_contrast=SHORT_CONTRAST, short_margin=SHORT_MARGIN):
    """Keep a zone when it lasts, or when a short stay is unusually clear."""
    out = np.full(len(hat), np.nan)
    i = 0
    n = len(hat)
    while i < n:
        if not np.isfinite(hat[i]):
            i += 1
            continue
        j = i + 1
        while j < n and np.isfinite(hat[j]) and abs(hat[j] - np.median(hat[i:j])) <= STAY_TOL:
            j += 1
        clear = (np.nanmedian(best[i:j]) >= short_contrast
                 and np.nanmedian(margin[i:j]) >= short_margin)
        if (j - i) >= MIN_STAY or clear:
            snapped = OFFSETS[int(np.argmin(np.abs(OFFSETS - np.median(hat[i:j]))))]
            out[i:j] = snapped
        i = j
    return out


def _day_vote(scored):
    """Best whole hour of each day, and its margin over hours an hour or more away."""
    vote = np.full(scored.shape[1], np.nan)
    margin = np.full(scored.shape[1], np.nan)
    hours = (OFFSETS % COARSE) == 0
    for i in range(scored.shape[1]):
        column = scored[:, i]
        if not np.isfinite(column[hours]).any():
            continue
        j = int(np.nanargmax(np.where(hours, column, -np.inf)))
        far = np.abs(OFFSETS - OFFSETS[j]) >= FAR
        rival = np.nanmax(column[far]) if np.isfinite(column[far]).any() else -np.inf
        vote[i] = OFFSETS[j]
        margin[i] = column[j] - rival
    return vote, margin


def _backdate(hat, vote, margin, min_margin, lookback):
    """Pull a change back through days that already vote for the new hour."""
    out = np.array(hat, float, copy=True)
    for i in range(1, len(hat)):
        if not (np.isfinite(hat[i]) and np.isfinite(hat[i - 1])):
            continue
        if abs(hat[i] - hat[i - 1]) < FAR:
            continue
        new, old = hat[i], hat[i - 1]
        start = i
        while start > 0 and i - (start - 1) <= lookback:
            chosen, gap, current = vote[start - 1], margin[start - 1], hat[start - 1]
            agrees = np.isfinite(chosen) and abs(chosen - new) <= STAY_TOL
            sure = np.isfinite(gap) and gap >= min_margin
            still_old = np.isfinite(current) and abs(current - old) <= STAY_TOL
            if not (agrees and sure and still_old):
                break
            start -= 1
        out[start:i] = new
    return out


def _drop_spikes(hat, far=SPIKE):
    """Remove a one-day jump that both neighbors disagree with."""
    out = np.array(hat, float, copy=True)
    for i in range(1, len(out) - 1):
        left, mid, right = out[i - 1], out[i], out[i + 1]
        if (np.isfinite(left) and np.isfinite(mid) and np.isfinite(right)
                and abs(left - right) <= FAR
                and abs(mid - left) > far and abs(mid - right) > far):
            out[i] = left
    return out


def _hour(scored):
    """Best whole hour of each day. Minutes, NaN where the day has no score."""
    out = np.full(scored.shape[1], np.nan)
    hours = (OFFSETS % COARSE) == 0
    for i in range(scored.shape[1]):
        column = scored[:, i]
        if not np.isfinite(column[hours]).any():
            continue
        j = int(np.nanargmax(np.where(hours, column, -np.inf)))
        out[i] = OFFSETS[j]
    return out


def _anchor(held, onset, lookback):
    """Date a confirmed change on the day the short window first showed it."""
    out = held.copy()
    for i in range(1, len(held)):
        if not (np.isfinite(held[i]) and np.isfinite(held[i - 1])) or held[i] == held[i - 1]:
            continue
        new = held[i]
        start = i
        while (start > 0 and i - (start - 1) <= lookback
               and np.isfinite(onset[start - 1]) and onset[start - 1] == new):
            start -= 1
        out[start:i] = new
    return out


def _settle(hat, held):
    """Snap a nearby call onto the confirmed hour. Blank days stay blank."""
    out = hat.copy()
    use = np.isfinite(out) & np.isfinite(held) & (np.abs(out - held) <= FAR)
    out[use] = held[use]
    return out


def _hold(hour, hold):
    """Stay on an hour until another hour has been the winner for ``hold`` days."""
    out = np.full(len(hour), np.nan)
    current = pending = np.nan
    run = 0
    for i, value in enumerate(hour):
        if not np.isfinite(value):
            out[i] = current
            pending, run = np.nan, 0
            continue
        if not np.isfinite(current) or value == current:
            current, pending, run = value, np.nan, 0
        elif value == pending:
            run += 1
            if run >= hold:
                current, pending, run = value, np.nan, 0
        else:
            pending, run = value, 1
        out[i] = current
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


