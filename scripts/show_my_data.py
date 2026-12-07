#!/usr/bin/env python3
"""Plot one mhealthdata npz file.

example: python scripts/show_my_data.py -i Wearable.npz -w 6 -f 2020-01-01 -t 2024-12-31
         python scripts/show_my_data.py -i Wearable.npz -d 2022-05-20
         python scripts/show_my_data.py -i Wearable.npz -w 1 -f all -n intervals.csv
"""

import argparse
import datetime as dt
from pathlib import Path

import numpy as np

# Sleep stages that count as time asleep (not awake, not in bed, not empty).
_ASLEEP = (3, 4, 5, 6, 7)
_AWAKE = 1
# Pixels across a saved png are the figure width in inches times this number.
_DPI = 200
_TZ_NONE = -1
# Switch to a coarser tick when a finer one would crowd YYYY-MM-DD labels.
_MAX_TICKS = 18

# Colour of each series: (colormap name, fraction from 0 to 1).
# Change the fraction to shift the hue. The maps run:
#   viridis  0.00 purple, 0.15 violet, 0.30 blue, 0.50 teal, 0.70 green, 1.00 yellow
#   plasma   0.00 blue, 0.25 purple, 0.55 red, 0.72 orange, 1.00 yellow
SERIES = {
    "steps": ("viridis", 0.55),   # dark green
    "sleep": ("viridis", 0.35),   # violet
    "bpm": ("plasma", 0.65),      # light red
    "tz": ("plasma", 0.80),       # orange
}
# Weekly sleep stages: (viridis fraction, level). 0 is purple, 0.45 is blue.
# The level is multiplied by _SLEEP_SCALE so a stage sits near a typical steps or bpm value.
SLEEP_WEEK = {
    7: ("deep", 0.05, 1),
    6: ("asleep", 0.12, 2),
    5: ("light", 0.18, 3),
    3: ("rem", 0.24, 4),
    4: ("restless", 0.30, 5),
    2: ("in bed", 0.36, 6),
    1: ("awake", 0.44, 7),
}
_SLEEP_SCALE = 10
# Interval marks sit on this horizontal line.
_INTERVAL_Y = 50
# The 18-week sheet is 3 columns by 6 rows, 16 by 9 inches, 200 dpi.
_SHEET_COLS, _SHEET_ROWS = 3, 6
_SHEET_SIZE = (16.0, 9.0)
_SHEET_DPI = 200
_TICK_LINE = "0.78"    # light grey, dashed, at each date tick
_RECORD_LINE = "0.40"  # darker grey, dashed, at the first and last day of the npz


def main(argv=None):
    """Plot one npz. ``argv`` defaults to the command-line arguments."""
    a = parser().parse_args(argv)
    if a.day is not None and a.weekly is not None:
        raise SystemExit("use either -d/--day or -w/--weekly, not both")
    out = Path(a.output) if a.output else Path.cwd()
    intervals = _read_intervals(a.intervals) if a.intervals else None
    if a.day is not None:
        plot_day(Path(a.input), out, a.day, sleep_stages=a.sleepstages, intervals=intervals)
        return
    if a.weekly is None:
        plot_overview(Path(a.input), out, sleep_stages=a.sleepstages)
        return
    plot_weekly(Path(a.input), out, per_figure=a.weekly, sleep_stages=a.sleepstages,
                date_from=a.date_from, date_to=a.date_to, intervals=intervals)


def parser():
    """Options for the overview plot and the weekly placeholder."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input", required=True, help="an mhealthdata npz file")
    p.add_argument("-o", "--output", default="",
                   help="folder for the png files (default: current directory)")
    p.add_argument("-w", "--weekly", nargs="?", const=18, default=None, type=_week_count,
                   help="weeks per image, 1 to 18; -w alone is 18 (default: 18). Without -w, one overview figure")
    p.add_argument("-d", "--day", default=None, type=_day_arg,
                   help="one day, YYYY-MM-DD, drawn like a week; cannot be combined with -w (default: none)")
    p.add_argument("-f", "--from", dest="date_from", default="2027-01-01", type=_date_arg,
                   help="first day included with -w, YYYY-MM-DD; none or all starts at the file (default: 2027-01-01)")
    p.add_argument("-t", "--to", dest="date_to", default=None, type=_date_arg,
                   help="last day included with -w, YYYY-MM-DD; none or all runs to the end of the file (default: none)")
    p.add_argument("-s", "--sleepstages", action="store_true",
                   help="split sleep into stages; without this, sleep is one band and awake counts toward duration (default: off)")
    p.add_argument("-n", "--intervals", default="",
                   help="csv of start,end minute indexes, drawn as dots on -w and -d (default: none)")
    return p


def _week_count(text):
    """1 to 18, the weeks drawn on one image."""
    try:
        n = int(text)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("weekly must be an integer from 1 to 18")
    if not 1 <= n <= 18:
        raise argparse.ArgumentTypeError("weekly must be from 1 to 18")
    return n


def _date_arg(text):
    """YYYY-MM-DD, or none/all for no bound. A shell cannot pass a Python None."""
    if text is None or str(text).strip().lower() in {"", "none", "all"}:
        return None
    try:
        return dt.date.fromisoformat(str(text))
    except ValueError:
        raise argparse.ArgumentTypeError("use YYYY-MM-DD, none, or all")


def _day_arg(text):
    """One calendar day, YYYY-MM-DD."""
    try:
        return dt.date.fromisoformat(str(text))
    except ValueError:
        raise argparse.ArgumentTypeError("use YYYY-MM-DD")


def plot_weekly(path, out_dir, per_figure=18, sleep_stages=False, date_from=None, date_to=None,
                intervals=None):
    """One png per batch of weeks. Steps, heart rate, and sleep share each axes."""
    plt = _pyplot()
    data = np.load(path, allow_pickle=False)
    if "idate" not in data.files:
        raise SystemExit(f"{path} has no idate array")
    n = len(data["idate"])
    if n % 7 != 0:
        raise SystemExit(f"{path} is not a whole number of weeks")
    dates = [dt.date.fromordinal(int(d)) for d in data["idate"]]
    if dates[0].weekday() != 0 or dates[-1].weekday() != 6:
        raise SystemExit(f"{path} does not start on Monday and end on Sunday")
    steps = np.asarray(data["steps"]) if "steps" in data.files else np.zeros((n, 1440), np.uint8)
    sleep = np.asarray(data["sleep"]) if "sleep" in data.files else np.zeros((n, 1440), np.uint8)
    bpm = np.asarray(data["bpm"]) if "bpm" in data.files else np.zeros((n, 1440), np.uint8)
    if not ((steps > 0).any() or (sleep > 0).any() or (bpm > 0).any()):
        raise SystemExit(f"{path} has no steps, sleep, or heart rate")
    weeks = _weeks_in_range(dates, date_from, date_to)
    if not weeks:
        start = date_from.isoformat() if date_from else "the start of the file"
        end = date_to.isoformat() if date_to else "the end of the file"
        print(f"no weeks from {start} to {end}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(weeks), per_figure):
        chunk = weeks[start:start + per_figure]
        dest = out_dir / f"{path.stem}_{dates[chunk[0] * 7].isoformat()}.png"
        _draw_week_batch(plt, dest, path.stem, dates, steps, sleep, bpm, chunk, sleep_stages,
                         intervals)
        print(dest)


def _weeks_in_range(dates, date_from, date_to):
    """Week indexes whose Monday–Sunday span meets [date_from, date_to].

    A week is kept whole, so a Wednesday start still draws the Monday before it.
    Weeks outside the npz are not added.
    """
    chosen = []
    for w in range(len(dates) // 7):
        monday = dates[w * 7]
        sunday = dates[w * 7 + 6]
        if date_from is not None and sunday < date_from:
            continue
        if date_to is not None and monday > date_to:
            continue
        chosen.append(w)
    return chosen


def _week_layout(n):
    """Rows, columns, figure size in inches, and dpi for ``n`` week panels.

    Eighteen weeks stay on the 16 by 9 inch sheet at 200 dpi. Fewer weeks use
    a shorter grid of the same cell size. A one-row image is raised to 3.2
    inches tall, and a single column to 10 inches wide, so a small batch stays
    readable. Dpi keeps the long edge near 3200 pixels.
    """
    if n <= 3:
        rows, cols = 1, n
    elif n == 4:
        rows, cols = 2, 2
    else:
        cols = _SHEET_COLS
        rows = (n + cols - 1) // cols
    if rows == _SHEET_ROWS and cols == _SHEET_COLS:
        return rows, cols, _SHEET_SIZE, _SHEET_DPI
    fig_w = _SHEET_SIZE[0] * cols / _SHEET_COLS
    if cols == 1:
        fig_w = max(fig_w, 10.0)
    fig_h = _SHEET_SIZE[1] * rows / _SHEET_ROWS
    if rows == 1:
        fig_h = max(fig_h, 3.2)
    dpi = int(round(3200 / max(fig_w, fig_h)))
    return rows, cols, (fig_w, fig_h), min(240, max(140, dpi))


def _draw_week_batch(plt, dest, stem, dates, steps, sleep, bpm, weeks, sleep_stages,
                     intervals=None):
    """One week per cell. The grid, figure size, and dpi follow how many weeks are in this image."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    rows, cols, figsize, dpi = _week_layout(len(weeks))
    fig, axes = plt.subplots(rows, cols, figsize=figsize, dpi=dpi, squeeze=False, layout="constrained")
    hours = np.arange(7 * 1440) / 60.0
    for i, w in enumerate(weeks):
        row, col = divmod(i, cols)
        _draw_week(axes[row, col], hours, dates[w * 7], steps[w * 7:(w + 1) * 7],
                   sleep[w * 7:(w + 1) * 7], bpm[w * 7:(w + 1) * 7], label_y=(col == 0),
                   sleep_stages=sleep_stages, intervals=intervals, origin=w * 7 * 1440,
                   length=len(dates) * 1440)
    for i in range(len(weeks), rows * cols):
        row, col = divmod(i, cols)
        axes[row, col].set_visible(False)
    handles = [
        Line2D([0], [0], color=_series_color("steps"), lw=1.2, label="steps"),
        Line2D([0], [0], color=_series_color("bpm"), lw=1.2, label="bpm"),
    ]
    if sleep_stages:
        handles += [
            Patch(facecolor=_cmap_color("viridis", frac), alpha=0.45, label=name)
            for name, frac, _level in (SLEEP_WEEK[c] for c in (7, 6, 5, 3, 4, 2, 1))
        ]
    else:
        handles.append(Patch(facecolor=_series_color("sleep"), alpha=0.45, label="sleep"))
    if intervals is not None and len(intervals):
        handles += _interval_handles(Line2D)
    fig.legend(handles=handles, loc="outside lower center", ncol=9, frameon=False, fontsize=8)
    first = dates[weeks[0] * 7]
    last = dates[weeks[-1] * 7 + 6]
    fig.suptitle(f"{stem} {first.isoformat()} - {last.isoformat()}")
    fig.savefig(dest)
    plt.close(fig)


def _draw_week(ax, hours, monday, steps, sleep, bpm, label_y, sleep_stages,
               intervals=None, origin=0, length=0):
    """Steps and heart rate as lines; sleep filled from zero, by stage or as one band at 100."""
    _week_sleep(ax, hours, sleep, sleep_stages)
    _week_steps(ax, hours, steps)
    _week_bpm(ax, hours, bpm)
    _week_days(ax)
    _draw_interval_dots(ax, intervals, origin, 7 * 1440, length)
    sleep_top = max(level for _, _, level in SLEEP_WEEK.values()) * _SLEEP_SCALE if sleep_stages else 100
    peak = max(_positive_max(steps), _positive_max(bpm), sleep_top, _INTERVAL_Y if intervals is not None else 0)
    ax.set_ylim(0, peak * 1.08 if peak > 0 else 1)
    ax.grid(True, axis="y", lw=0.4, alpha=0.4)
    ax.tick_params(labelsize=6)
    if not label_y:
        ax.tick_params(labelleft=False)
    ax.set_title(f"{monday.isoformat()}  –  {(monday + dt.timedelta(days=6)).isoformat()}",
                 loc="center", fontsize=8)
    ax.set_xticks([12 + 24 * d for d in range(7)])
    ax.set_xticklabels([(monday + dt.timedelta(days=d)).strftime("%a %d") for d in range(7)], fontsize=6)


def _positive_max(week):
    """Largest value in the week, or 0 when the week is empty."""
    y = np.asarray(week, np.float64)
    return float(y.max()) if y.size and y.max() > 0 else 0.0


def _week_steps(ax, hours, week):
    """Steps as a filled line on one week axis."""
    y = np.asarray(week, np.float64).ravel()
    color = _series_color("steps")
    ax.fill_between(hours, 0, y, color=color, alpha=0.35, linewidth=0, zorder=2)
    ax.plot(hours, y, color=color, lw=0.5, zorder=3)


def _week_bpm(ax, hours, week):
    """Solid line on measured minutes; a dashed line linearly joins each gap."""
    y = np.asarray(week, np.float64).ravel()
    y[y <= 0] = np.nan
    color = _series_color("bpm")
    ax.plot(hours, y, color=color, lw=0.6, zorder=4)
    idx = np.flatnonzero(np.isfinite(y))
    for g in np.flatnonzero(np.diff(idx) > 1):
        i, j = int(idx[g]), int(idx[g + 1])
        ax.plot([hours[i], hours[j]], [y[i], y[j]], color=color, lw=0.6, ls="--", zorder=3)


def plot_day(path, out_dir, day, sleep_stages=False, intervals=None):
    """One png of a single day. Steps, heart rate, and sleep share the axes, as on a week panel."""
    plt = _pyplot()
    data = np.load(path, allow_pickle=False)
    if "idate" not in data.files:
        raise SystemExit(f"{path} has no idate array")
    dates = [dt.date.fromordinal(int(d)) for d in data["idate"]]
    if day not in dates:
        print(f"no day {day.isoformat()}")
        return
    i = dates.index(day)
    steps = np.asarray(data["steps"][i]) if "steps" in data.files else np.zeros(1440, np.uint8)
    sleep = np.asarray(data["sleep"][i]) if "sleep" in data.files else np.zeros(1440, np.uint8)
    bpm = np.asarray(data["bpm"][i]) if "bpm" in data.files else np.zeros(1440, np.uint8)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{path.stem}_{day.isoformat()}.png"
    _draw_day(plt, dest, path.stem, day, steps, sleep, bpm, sleep_stages,
              intervals=intervals, origin=i * 1440, length=len(dates) * 1440)
    print(dest)


def _draw_day(plt, dest, stem, day, steps, sleep, bpm, sleep_stages, intervals=None, origin=0,
              length=0):
    """One axes, midnight to midnight. Same series as a week cell, on a 24-hour axis."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig_w, fig_h, dpi = 10.0, 3.2, 240
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi, layout="constrained")
    hours = np.arange(1440) / 60.0
    _week_sleep(ax, hours, sleep, sleep_stages)
    _week_steps(ax, hours, steps)
    _week_bpm(ax, hours, bpm)
    for h in (6, 12, 18):
        ax.axvline(h, color=_TICK_LINE, ls="--", lw=0.6, zorder=0)
    ax.set_xlim(0, 24)
    _draw_interval_dots(ax, intervals, origin, 1440, length)
    sleep_top = max(level for _, _, level in SLEEP_WEEK.values()) * _SLEEP_SCALE if sleep_stages else 100
    peak = max(_positive_max(steps), _positive_max(bpm), sleep_top, _INTERVAL_Y if intervals is not None else 0)
    ax.set_ylim(0, peak * 1.08 if peak > 0 else 1)
    ax.grid(True, axis="y", lw=0.4, alpha=0.4)
    ax.tick_params(labelsize=8)
    ax.set_title(day.isoformat(), loc="center", fontsize=10)
    ax.set_xticks(list(range(0, 24, 3)))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 3)], fontsize=8)
    handles = [
        Line2D([0], [0], color=_series_color("steps"), lw=1.2, label="steps"),
        Line2D([0], [0], color=_series_color("bpm"), lw=1.2, label="bpm"),
    ]
    if sleep_stages:
        handles += [
            Patch(facecolor=_cmap_color("viridis", frac), alpha=0.45, label=name)
            for name, frac, _level in (SLEEP_WEEK[c] for c in (7, 6, 5, 3, 4, 2, 1))
        ]
    else:
        handles.append(Patch(facecolor=_series_color("sleep"), alpha=0.45, label="sleep"))
    if intervals is not None and len(intervals):
        handles += _interval_handles(Line2D)
    fig.legend(handles=handles, loc="outside lower center", ncol=9, frameon=False, fontsize=8)
    fig.suptitle(stem)
    fig.savefig(dest)
    plt.close(fig)


def _read_intervals(path):
    """Start and end minute indexes from a csv. A header row names the columns ``start`` and ``end``."""
    import csv
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"{path} is not a file")
    rows = []
    with path.open(newline="") as f:
        reader = csv.reader(f)
        first = next(reader, None)
        if first is None:
            return np.zeros((0, 2), np.int64)
        keys = [c.strip().lower() for c in first]
        if "start" in keys and "end" in keys:
            i0, i1 = keys.index("start"), keys.index("end")
            body = reader
        else:
            i0, i1 = 0, 1
            body = [first, *reader]
        for row in body:
            if len(row) <= max(i0, i1) or not row[i0].strip():
                continue
            try:
                rows.append((int(row[i0]), int(row[i1])))
            except ValueError:
                raise SystemExit(f"{path} has a start,end pair that is not two integers")
    return np.array(rows, np.int64).reshape(-1, 2)


# Start is blue-violet, end is blue-green, both on viridis.
_INTERVAL_START = 0.22
_INTERVAL_END = 0.55


def _interval_handles(Line2D):
    """Legend marks for the two interval series."""
    return [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=_cmap_color("viridis", frac),
               markeredgecolor="0.35", markersize=4, alpha=0.92, label=name)
        for name, frac in (("start", _INTERVAL_START), ("end", _INTERVAL_END))
    ]


def _draw_interval_dots(ax, intervals, origin, n_minutes, length):
    """Start indexes in one array, end indexes in another, both on the line y = 50.

    An index before the file or past its end is drawn at the wrapped minute.
    """
    if intervals is None or len(intervals) == 0 or length <= 0:
        return
    starts, ends = [], []
    right = origin + n_minutes
    for start, end in np.asarray(intervals, np.int64):
        start_at = _loop_index(int(start), length, edge=False)
        end_at = _loop_index(int(end), length, edge=True)
        if origin <= start_at < right:
            starts.append(start_at - origin)
        if origin <= end_at <= right:
            ends.append(end_at - origin)
    for minutes, frac in ((starts, _INTERVAL_START), (ends, _INTERVAL_END)):
        if not minutes:
            continue
        x = np.asarray(minutes, np.float64) / 60.0
        ax.scatter(x, np.full(len(x), _INTERVAL_Y), s=14, color=_cmap_color("viridis", frac),
                   alpha=0.92, edgecolors="0.35", linewidths=0.4, zorder=6)


def _loop_index(index, length, edge):
    """Map an index onto the file. An end exactly at the file length stays on the right edge."""
    if edge and index == length:
        return index
    if index < 0 or index >= length:
        return index % length
    return index


def _week_sleep(ax, hours, week, sleep_stages):
    """Transparent step fill from zero. Stages use their scaled level; otherwise one band at 100."""
    codes = np.asarray(week).ravel()
    step = float(hours[1] - hours[0]) if len(hours) > 1 else 1.0
    x = np.append(hours, hours[-1] + step)
    if not sleep_stages:
        y = np.where(np.isin(np.append(codes, 0), _ASLEEP + (_AWAKE,)), 100.0, np.nan)
        ax.fill_between(x, 0, y, step="post", color=_series_color("sleep"), alpha=0.45, linewidth=0, zorder=1)
        return
    for code, (_name, frac, level) in SLEEP_WEEK.items():
        y = np.where(np.append(codes, 0) == code, level * _SLEEP_SCALE, np.nan)
        ax.fill_between(x, 0, y, step="post", color=_cmap_color("viridis", frac),
                        alpha=0.45, linewidth=0, zorder=1)


def _week_days(ax):
    """Light dashed line at each midnight inside the week."""
    for h in range(24, 168, 24):
        ax.axvline(h, color=_TICK_LINE, ls="--", lw=0.6, zorder=0)
    ax.set_xlim(0, 168)


def plot_overview(path, out_dir, sleep_stages=False):
    """Whole-range figure: steps, sleep, heart rate, time zone. Writes ``<stem>.png``."""
    plt = _pyplot()
    data = np.load(path, allow_pickle=False)
    if "idate" not in data.files:
        raise SystemExit(f"{path} has no idate array")
    dates = [dt.date.fromordinal(int(d)) for d in data["idate"]]
    steps = _daily_sum(data["steps"]) if "steps" in data.files else _nan(len(dates))
    sleep = _sleep_hours(data["sleep"], include_awake=not sleep_stages) if "sleep" in data.files else _nan(len(dates))
    bpm = _daily_mean(data["bpm"]) if "bpm" in data.files else _nan(len(dates))
    tz = _tz_hours(data["tz"]) if "tz" in data.files else _nan(len(dates))

    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True, layout="constrained")
    panels = (
        (steps, "steps", "Steps (daily totals)", "N steps", None),
        (sleep, "sleep", "Sleep (duration per day)", "N hours", None),
        (bpm, "bpm", "bpm (daily average)", "bpm", None),
        (tz, "tz", "Time zone", "h", (-12, 12)),
    )
    ticks = date_ticks(dates[0], dates[-1])
    for ax, (y, key, title, ylabel, ylim) in zip(axes, panels):
        _mark_dates(ax, ticks, dates[0], dates[-1])
        ax.plot(dates, y, color=_series_color(key), lw=0.7, zorder=2)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", lw=0.4, alpha=0.5)
        if ylim is not None:
            ax.set_ylim(*ylim)
            ax.set_yticks([-12, -6, 0, 6, 12])
            ax.axhline(0, color="0.6", lw=0.5, zorder=1)
    axes[-1].set_xlim(min(dates[0], ticks[0]), max(dates[-1], ticks[-1]))
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels([d.isoformat() for d in ticks], rotation=45, ha="right")
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    fig.suptitle(path.stem)

    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{path.stem}.png"
    fig.savefig(dest, dpi=_DPI)
    plt.close(fig)
    print(dest)


def date_ticks(first, last):
    """
    Calendar ticks for ``[first, last]``.

    Month starts (the 1st) while they stay readable, otherwise 1 Jan and 1 Jun,
    otherwise 1 Jan of each year. One extra tick is added outside an edge when the
    data runs more than halfway to the next tick.
    """
    months = _month_starts(first, last)
    if len(months) <= _MAX_TICKS:
        ticks = months or [first, last]
    else:
        halves = [d for d in months if d.month in (1, 6)]
        if 2 <= len(halves) <= _MAX_TICKS:
            ticks = halves
        else:
            years = [d for d in months if d.month == 1]
            ticks = years or halves or months
    return _with_edge_ticks(ticks, first, last)


def _with_edge_ticks(ticks, first, last):
    """Append the next calendar tick where the data overhangs by more than half a gap."""
    if len(ticks) < 2:
        return ticks
    ticks = list(ticks)
    if ticks[0] - first > (ticks[1] - ticks[0]) / 2:
        ticks.insert(0, _shift_tick(ticks[0], ticks[1], -1))
    if last - ticks[-1] > (ticks[-1] - ticks[-2]) / 2:
        ticks.append(_shift_tick(ticks[-2], ticks[-1], +1))
    return ticks


def _shift_tick(a, b, sign):
    """One step before ``a`` (sign -1) or after ``b`` (sign +1), matching the a-to-b gap."""
    if a.day != 1 or b.day != 1:
        delta = b - a
        return a - delta if sign < 0 else b + delta
    base = a if sign < 0 else b
    if {a.month, b.month} == {1, 6}:
        if base.month == 1:
            return dt.date(base.year - 1, 6, 1) if sign < 0 else dt.date(base.year, 6, 1)
        return dt.date(base.year, 1, 1) if sign < 0 else dt.date(base.year + 1, 1, 1)
    step = (b.year - a.year) * 12 + (b.month - a.month)
    month = base.month - 1 + sign * step
    return dt.date(base.year + month // 12, month % 12 + 1, 1)


def _mark_dates(ax, ticks, first, last):
    """Light dashed lines on the date ticks; darker lines on the first and last stored day."""
    for t in ticks:
        ax.axvline(t, color=_TICK_LINE, ls="--", lw=0.7, zorder=0)
    ax.axvline(first, color=_RECORD_LINE, ls="--", lw=0.9, zorder=0)
    ax.axvline(last, color=_RECORD_LINE, ls="--", lw=0.9, zorder=0)


def _series_color(key):
    """RGBA from the fraction stored in ``SERIES``."""
    return _cmap_color(*SERIES[key])


def _cmap_color(name, frac):
    """RGBA at ``frac`` along a matplotlib colormap."""
    import matplotlib
    return matplotlib.colormaps[name](frac)


def _month_starts(first, last):
    """The 1st of each month from ``first`` through ``last``."""
    y, m = first.year, first.month
    d = dt.date(y, m, 1)
    if d < first:
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        d = dt.date(y, m, 1)
    out = []
    while d <= last:
        out.append(d)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        d = dt.date(y, m, 1)
    return out


def _daily_sum(track):
    """Sum of each day's minutes. Days with no samples are missing."""
    x = np.asarray(track, np.float64)
    total = x.sum(axis=1)
    total[(x > 0).sum(axis=1) == 0] = np.nan
    return total


def _sleep_hours(sleep, include_awake=False):
    """Hours asleep per day. Days with no sleep record are missing. Awake counts only when asked."""
    x = np.asarray(sleep)
    codes = _ASLEEP + (_AWAKE,) if include_awake else _ASLEEP
    asleep = np.isin(x, codes)
    hours = asleep.sum(axis=1) / 60.0
    hours[(x > 0).sum(axis=1) == 0] = np.nan
    return hours


def _daily_mean(track):
    """Mean of the minutes that have a sample."""
    x = np.asarray(track, np.float64)
    n = (x > 0).sum(axis=1)
    return np.divide(x.sum(axis=1), n, out=np.full(len(x), np.nan), where=n > 0)


def _tz_hours(tz):
    """Offset in hours. Unknown days (``-1``) are missing; negative offsets are real."""
    z = np.asarray(tz)
    hours = z.astype(np.float64) / 60.0
    hours[z == _TZ_NONE] = np.nan
    return hours


def _nan(n):
    """``n`` missing values."""
    return np.full(n, np.nan)


def _pyplot():
    """Matplotlib's pyplot, with a non-interactive backend. Quit when it is not installed."""
    try:
        import matplotlib
    except ImportError:
        raise SystemExit("show_my_data.py needs matplotlib. Install it with: pip install matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


if __name__ == "__main__":
    main()
