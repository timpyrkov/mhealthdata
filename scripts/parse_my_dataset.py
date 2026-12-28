#!/usr/bin/env python3
"""Published wearable dataset -> one week-padded npz per sample.

The dataset is detected from the input contents (zip, unpacked folder, or a folder holding them).
Writes OUT/dailynpz/<sample>.npz and copies the non-bulk files (userdata, labels) to OUT/.

example: python scripts/parse_my_dataset.py -i ~/data/SNYDER/CSV -o out
"""

import sys
import argparse
from collections import Counter

from mhealthdata.datasets import DatasetLoader, UnknownDatasetError


def main(argv=None):
    """Detect and parse one dataset. ``argv`` defaults to the command-line arguments."""
    a = parser().parse_args(argv)
    try:
        ds = DatasetLoader(a.input)
    except (UnknownDatasetError, FileNotFoundError) as e:
        print(f"warning: {e}", file=sys.stderr)
        sys.exit(1)
    with ds:
        print(f"{ds.name} [{ds.key}]: {len(ds.samples)} samples")
        run = ds.save(a.output, dtype="uint16" if a.uint16 else "uint8", samples=a.samples, progress=not a.quiet)
    report(run)
    return run


def parser():
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input", required=True, help="dataset zip, its folder, or a folder that holds them")
    p.add_argument("-o", "--output", required=True, help="output folder (npz files go to OUT/dailynpz/)")
    p.add_argument("-s", "--samples", nargs="+", metavar="ID",
                   help="only these samples; non-bulk files are then not copied (default: all)")
    p.add_argument("-q", "--quiet", action="store_true", help="hide the progress bar (default: off)")
    p.add_argument("--uint16", action="store_true",
                   help="store steps, bpm, rhr, hrv and weight as uint16 (0-65535) instead of uint8 (0-255); sleep stays uint8 (default: off)")
    return p


def report(run):
    """Print the counts by status, the platforms, the notes, and the time."""
    print(f"{run['npz_files']} npz files in {run['out_dir']}/dailynpz, {len(run['copied'])} other files copied, "
          f"{run['seconds']} s")
    print("status:", ", ".join(f"{v} {k}" for k, v in sorted(run["status"].items())))
    plat = Counter((r["platform"], r["device"]) for r in run["samples"] if r["status"] != "empty")
    print("platform / device:", ", ".join(f"{p} / {d}: {n}" for (p, d), n in plat.most_common()))
    for k, v in sorted(run["notes"].items()):
        print(f"note: {k}: {v}")
    print(f"userdata: {run['userdata']}")
    print(f"log: {run['log']}")


if __name__ == "__main__":
    main()
