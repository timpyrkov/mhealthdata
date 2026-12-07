#!/usr/bin/env python3
"""Naive calendar-day sleep next to interval sleep for the example week.

example: python docs/example/calc_durations.py
"""

import csv
import datetime as dt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NPZ = HERE / "sample.npz"
CSV = HERE / "intervals.csv"
OUT = HERE / "sleep_durations.png"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(NPZ, allow_pickle=False) as raw:
        sleep = np.asarray(raw["sleep"])
        dates = [dt.date.fromordinal(int(d)) for d in raw["idate"]]
    # Every recorded stage. An empty minute is not sleep, so a 1–5 min break stays out.
    naive = (sleep > 0).sum(axis=1).astype(np.float64) / 60.0
    corrected = np.zeros(len(naive), np.float64)
    with CSV.open(newline="") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            try:
                start, end = int(row[0]), int(row[1])
            except ValueError:
                continue
            day = end // 1440
            if day >= len(corrected):
                day = len(corrected) - 1
            corrected[day] += (end - start) / 60.0

    from matplotlib.lines import Line2D
    labels = [d.strftime("%a %d") for d in dates]
    x = np.arange(len(labels))
    width, gap = 0.34, 0.08
    naive_color = matplotlib.colormaps["viridis"](0.30)
    corrected_color = matplotlib.colormaps["viridis"](0.72)
    # Same sheet proportions as a one-week or one-day figure: 10 by 3.2 inches.
    fig, ax = plt.subplots(figsize=(10.0, 3.2), dpi=240, layout="constrained")
    shift = (width + gap) / 2
    ax.bar(x - shift, naive, width, fill=False, edgecolor=naive_color,
           hatch="//", linewidth=1.0, label="Naive")
    ax.bar(x + shift, corrected, width, fill=False, edgecolor=corrected_color,
           hatch="//", linewidth=1.0, label="Corrected")
    red = matplotlib.colormaps["plasma"](0.55)
    for i, level in enumerate(corrected):
        left = x[i] - shift - width / 2
        right = x[i] - shift + width / 2
        ax.plot([left, right], [level, level], color=red, ls="--", lw=1.3, zorder=5)
    ax.set_ylabel("hours")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, max(float(naive.max()), float(corrected.max())) * 1.18)
    ax.grid(True, axis="y", lw=0.4, alpha=0.5)
    handles, legend_labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color=red, ls="--", lw=1.3, label="mismatch"))
    legend_labels.append("mismatch")
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"Sleep duration  {dates[0].isoformat()} – {dates[-1].isoformat()}")
    fig.savefig(OUT)
    print(OUT)
    for label, a, b in zip(labels, naive, corrected):
        print(f"{label}  naive {a:.2f} h   corrected {b:.2f} h")


if __name__ == "__main__":
    main()
