#!/usr/bin/env python3
"""Samsung Health export -> minute-wise npz files.

example: python scripts/parse_my_samsunghealth.py -i samsunghealth.zip -o out
"""

import argparse

from mhealthdata import SamsungHealthLoader


def main(argv=None):
    """Parse one Samsung Health export. ``argv`` defaults to the command-line arguments."""
    a = parser().parse_args(argv)
    wd = SamsungHealthLoader(a.input)
    run = wd.save(a.output, localize=a.localize, tz_file=a.usetzfromfile, dtype="uint16" if a.uint16 else "uint8")
    report(run)
    return run


def parser():
    """Same options as the Apple Health and Fitbit example scripts."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input", required=True, help="export zip, or a folder that holds one")
    p.add_argument("-o", "--output", required=True, help="folder for the npz files")
    p.add_argument("-l", "--localize", action="store_true",
                   help="put every track on local time; unknown days take the nearest observed offset (default: off)")
    p.add_argument("-u", "--usetzfromfile",
                   help="time-zone file (motionscope_locations_v1 JSON); replaces the offset on each day it covers (default: none)")
    p.add_argument("-q", "--quiet", action="store_true", help="hide the progress bar (default: off)")
    p.add_argument("--uint16", action="store_true",
                   help="store steps, bpm, rhr, hrv and weight as uint16 (0-65535) instead of uint8 (0-255); sleep stays uint8 (default: off)")
    return p


def report(run):
    """Print the day span, the file count, and any warnings."""
    print(f"{run['n_days']} days, {run['first_day']} .. {run['last_day']}")
    print(f"{len(run['files'])} files, {run['seconds_total']} s")
    for w in run.get("warnings") or []:
        print("warning:", w)


if __name__ == "__main__":
    main()
