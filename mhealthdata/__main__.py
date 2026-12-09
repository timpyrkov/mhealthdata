# -*- coding: utf-8 -*-
"""
Command line:

    python -m mhealthdata {applehealth,samsunghealth,fitbit,googlehealth} IN OUT [-l] [-u FILE] [--uint16]

IN is an export zip, a user folder holding one export, or a folder of user folders
(then each user is written to OUT/<user>/).
"""

import os
import sys
import argparse


def _platforms():
    """Platform name to its reader, a detector, and the help line."""
    from mhealthdata import applehealth, samsunghealth, fitbit, googlehealth

    def is_applehealth_export(p):
        """True when the path holds an Apple Health export."""
        try:
            applehealth.find_export_xml(p)
            return True
        except (FileNotFoundError, ValueError, OSError):
            return False

    return {
        "applehealth": (applehealth.process, is_applehealth_export, "Apple Health export (zip)"),
        "samsunghealth": (samsunghealth.process, samsunghealth.is_samsunghealth_export,
                          "Samsung Health export (zip or folder)"),
        "fitbit": (fitbit.process, fitbit.is_fitbit_export, "Fitbit export MyFitbitData (zip or folder)"),
        "googlehealth": (googlehealth.process, googlehealth.is_googlehealth_export,
                         "Google Health (formerly Google Fit) Takeout zip or folder"),
    }


def _user_dirs(path, detect):
    """Subfolders that hold an export; empty if ``path`` itself holds one."""
    if detect(path):
        return []
    out = []
    for d in sorted(os.listdir(path)):
        p = os.path.join(path, d)
        if os.path.isdir(p) and not d.startswith("."):
            if detect(p):
                out.append(d)
            else:
                print(f"skip {d}: no export found", file=sys.stderr)
    return out


def main(argv=None):
    """Read one platform's export and write its npz files.

    Parameters
    ----------
    argv : list of str, optional
        Arguments, without the program name. The command line is used when omitted.
    """
    platforms = _platforms()
    ap = argparse.ArgumentParser(prog="python -m mhealthdata",
                                 description="Wearable exports -> minute-wise npz files")
    sub = ap.add_subparsers(dest="platform", required=True)
    for name, (_, _, help_) in platforms.items():
        p = sub.add_parser(name, help=help_)
        p.add_argument("input", help="export zip, user folder, or folder of user folders")
        p.add_argument("output", help="output folder")
        p.add_argument("-l", "--localize", action="store_true",
                       help="put all tracks on local time; unknown days take the nearest observed offset")
        p.add_argument("-u", "--usetzfromfile",
                       help="time-zone file (motionscope_locations_v1 JSON); replaces the offset on each day it covers")
        p.add_argument("-q", "--quiet", action="store_true", help="no progress bar")
        p.add_argument("--uint16", action="store_true",
                       help="store steps, bpm, rhr, hrv and weight as uint16 (0-65535) instead of uint8 (0-255); "
                            "sleep stays uint8")
    a = ap.parse_args(argv)

    process, detect, _ = platforms[a.platform]
    inp = os.path.expanduser(a.input)
    out = os.path.expanduser(a.output)
    users = _user_dirs(inp, detect) if os.path.isdir(inp) else []
    jobs = [(os.path.join(inp, u), os.path.join(out, u), u) for u in users] or [(inp, out, None)]
    kw = dict(progress=not a.quiet) if a.platform in ("applehealth", "googlehealth") else {}
    for src, dst, user in jobs:
        print(f"{src} -> {dst}", file=sys.stderr)
        run = process(src, dst, user=user, localize=a.localize, tz_file=a.usetzfromfile,
                      dtype="uint16" if a.uint16 else "uint8", **kw)
        print(f"  {run['n_days']} days {run['first_day']}..{run['last_day']}, "
              f"{len(run['files'])} files, {run['seconds_total']} s, peak {run['peak_rss_mb_process']} MB",
              file=sys.stderr)
        for w in run["warnings"]:
            print("  warning:", w, file=sys.stderr)


if __name__ == "__main__":
    main()
