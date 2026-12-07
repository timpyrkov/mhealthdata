#!/usr/bin/env python3
"""Copy one npz with steps, sleep, and bpm on local time.

example: python scripts/localize_my_data.py -i Wearable.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np

from mhealthdata.export import save_npz
from mhealthdata.tz import TRACKS, localize


def main(argv=None):
    """Write a local-time copy of one npz. ``argv`` defaults to the command line."""
    a = parser().parse_args(argv)
    src = Path(a.input).expanduser()
    dest = Path(a.output).expanduser() if a.output else src.with_name(src.stem + "_loc" + src.suffix)
    if not src.is_file():
        raise SystemExit(f"{src} is not a file")
    if dest.resolve() == src.resolve():
        raise SystemExit(f"refusing to overwrite {src}; pass a different -o")
    data = _load(src)
    tz_file = str(Path(a.usetzfromfile).expanduser()) if a.usetzfromfile else None
    try:
        out = localize(data, tz_file=tz_file)
    except ValueError as err:
        raise SystemExit(str(err)) from None
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_npz(dest, out)
    clocks = json.loads(str(out["metadata"]))
    shown = ", ".join(f"{k} {clocks[k + '_clock']}" for k in TRACKS if k in out)
    print(f"{dest}  {shown}")
    return dest


def parser():
    """Input npz, optional output path, optional time-zone file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input", required=True, help="an mhealthdata npz file")
    p.add_argument("-o", "--output", default="",
                   help="output npz path (default: input name with _loc before the extension)")
    p.add_argument("-u", "--usetzfromfile",
                   help="time-zone file (motionscope_locations_v1 JSON); replaces the offset on each day it covers (default: none)")
    return p


def _load(path):
    """Arrays of one npz, copied out of the archive."""
    with np.load(path, allow_pickle=False) as raw:
        data = {k: np.array(raw[k]) for k in raw.files}
    missing = [k for k in ("idate", "tz", "tz_src", "metadata") if k not in data]
    if missing:
        raise SystemExit(f"{path} is missing {', '.join(missing)}")
    return data


if __name__ == "__main__":
    main()
