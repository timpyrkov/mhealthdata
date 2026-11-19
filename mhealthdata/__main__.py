# -*- coding: utf-8 -*-
"""
Command line:

    python -m mhealthdata healthkit IN OUT [-l] [--tz-file F] [--device-map F]

IN is an export zip, a user folder holding one zip, or a folder of user folders
(then each user is written to OUT/<user>/).
"""

import os
import sys
import argparse


def _user_dirs(path):
    """Subfolders that hold an export; empty if ``path`` itself holds one."""
    from mhealthdata.healthkit import find_export_xml
    try:
        find_export_xml(path)
        return []
    except (FileNotFoundError, ValueError):
        pass
    out = []
    for d in sorted(os.listdir(path)):
        p = os.path.join(path, d)
        if os.path.isdir(p) and not d.startswith("."):
            try:
                find_export_xml(p)
                out.append(d)
            except (FileNotFoundError, ValueError) as e:
                print(f"skip {d}: {e}", file=sys.stderr)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m mhealthdata",
                                 description="Wearable exports -> minute-wise npz files")
    sub = ap.add_subparsers(dest="platform", required=True)
    hk = sub.add_parser("healthkit", help="Apple Health export (zip)")
    hk.add_argument("input", help="export zip, user folder, or folder of user folders")
    hk.add_argument("output", help="output folder")
    hk.add_argument("-l", "--localize", action="store_true",
                    help="put all tracks on local time; unknown days take the nearest observed offset")
    hk.add_argument("--tz-file", help="time-zone file (motionscope_locations_v1 JSON)")
    hk.add_argument("--tz-file-override", action="store_true",
                    help="let --tz-file replace observed time zones too (default: fill unknown days only)")
    hk.add_argument("--device-map", help="JSON: source name -> mobile|wearable|mobapp")
    hk.add_argument("-q", "--quiet", action="store_true", help="no progress bar")
    a = ap.parse_args(argv)

    from mhealthdata import healthkit
    inp = os.path.expanduser(a.input)
    out = os.path.expanduser(a.output)
    users = _user_dirs(inp) if os.path.isdir(inp) else []
    jobs = [(os.path.join(inp, u), os.path.join(out, u), u) for u in users] or [(inp, out, None)]
    for src, dst, user in jobs:
        print(f"{src} -> {dst}", file=sys.stderr)
        run = healthkit.process(src, dst, user=user, localize=a.localize, tz_file=a.tz_file,
                                tz_file_override=a.tz_file_override, device_map=a.device_map,
                                progress=not a.quiet)
        print(f"  {run['n_days']} days {run['first_day']}..{run['last_day']}, "
              f"{len(run['files'])} files, {run['seconds_total']} s, peak {run['peak_rss_mb_process']} MB",
              file=sys.stderr)
        for w in run["warnings"]:
            print("  warning:", w, file=sys.stderr)


if __name__ == "__main__":
    main()
