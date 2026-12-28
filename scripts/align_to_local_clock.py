#!/usr/bin/env python3
"""Copy one npz with steps, sleep and bpm all on the Local clock.

Each track's input clock comes from the per-track keys, then -p, then the file's
metadata. Tracks on the other clock move by the daily offset tz: from -u where
it covers, then the file's own tz, then tz_fix comparing the UTC and Local
tracks. The baseline track never moves. Then sleep is checked against steps and
heart rate on the shared clock; a run of days moves only when it confidently
beats no move (--no-drift turns this off). Every clock in metadata becomes
Local; each track that could move gets <track>_shift (minutes per day).

examples:
  python scripts/align_to_local_clock.py -i Wearable.npz -u locations.json
  python scripts/align_to_local_clock.py -i FITBIT0001.npz -o aligned/ -p Fitbit -c Local -b steps
"""

import argparse
import sys

from mhealthdata.align import align_file

TARGET = "Local"


def main(argv=None):
    """Write a Local-clock copy of one npz. ``argv`` defaults to the command line."""
    a = parser().parse_args(argv)
    clocks = {t: a.clock for t in ("steps", "sleep", "bpm")} if a.clock else {}
    for t in ("steps", "sleep", "bpm"):
        if getattr(a, t + "_clock"):
            clocks[t] = getattr(a, t + "_clock")
    dest = a.output or a.input.rsplit(".npz", 1)[0] + "_loc.npz"
    try:
        dest, line = align_file(a.input, dest, TARGET, platform=a.platform, clocks=clocks or None,
                                baseline=a.baseline, tz_file=a.usetzfromfile, drift=not a.no_drift)
    except ValueError as err:
        raise SystemExit(f"{a.input}: {err}") from None
    print(line, flush=True)
    return dest


def parser():
    """Input, output, platform, clocks, baseline, time-zone file, drift check."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input", required=True, help="an mhealthdata npz file")
    p.add_argument("-o", "--output", default="",
                   help="output npz, or an existing folder to write the input name into "
                        "(default: input name with _loc before the extension)")
    p.add_argument("-p", "--platform",
                   help="input layout: Fitbit, SamsungHealth, AppleHealth or GoogleHealth; "
                        "replaces the platform in metadata (default: from metadata)")
    p.add_argument("-c", "--clock", choices=("UTC", "Local"),
                   help="clock of all three tracks in the input; replaces the platform layout (default: none)")
    for t in ("steps", "sleep", "bpm"):
        p.add_argument(f"--{t}-clock", choices=("UTC", "Local"),
                       help=f"clock of {t} in the input; wins over -c and -p (default: none)")
    p.add_argument("-b", "--baseline", choices=("steps", "sleep", "bpm"),
                   help="track that never moves; must be on the Local clock "
                        "(default: first of steps, bpm, sleep on that clock)")
    p.add_argument("-u", "--usetzfromfile",
                   help="time-zone file (motionscope_locations_v1 JSON); its offset wins on the days it covers")
    p.add_argument("--no-drift", action="store_true",
                   help="skip checking sleep against steps and heart rate on the shared clock")
    return p


if __name__ == "__main__":
    main()
