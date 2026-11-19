# -*- coding: utf-8 -*-
"""
Command line:

    python -m mhealthdata {healthkit,samsung,fitbit} IN OUT [-l] [--tz-file F] [--device-map F]

IN is an export zip, a user folder holding one export, or a folder of user folders
(then each user is written to OUT/<user>/).
"""

import os
import sys
import argparse


def _platforms():
    from mhealthdata import healthkit, samsung, fitbit

    def hk_ok(p):
        try:
            healthkit.find_export_xml(p)
            return True
        except (FileNotFoundError, ValueError, OSError):
            return False

    return {
        "healthkit": (healthkit.process, hk_ok, "Apple Health export (zip)"),
        "samsung": (samsung.process, samsung.is_samsung_export, "Samsung Health export (zip or folder)"),
        "fitbit": (fitbit.process, fitbit.is_fitbit_export, "Fitbit export MyFitbitData (zip or folder)"),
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
        p.add_argument("--tz-file", help="time-zone file (motionscope_locations_v1 JSON)")
        p.add_argument("--tz-file-override", action="store_true",
                       help="let --tz-file replace observed time zones too (default: fill unknown days only)")
        if name == "healthkit":
            p.add_argument("--device-map", help="JSON: source name -> mobile|wearable|mobapp")
        p.add_argument("-q", "--quiet", action="store_true", help="no progress bar")
    a = ap.parse_args(argv)

    process, detect, _ = platforms[a.platform]
    inp = os.path.expanduser(a.input)
    out = os.path.expanduser(a.output)
    users = _user_dirs(inp, detect) if os.path.isdir(inp) else []
    jobs = [(os.path.join(inp, u), os.path.join(out, u), u) for u in users] or [(inp, out, None)]
    kw = {}
    if a.platform == "healthkit":
        kw = dict(device_map=a.device_map, progress=not a.quiet)
    for src, dst, user in jobs:
        print(f"{src} -> {dst}", file=sys.stderr)
        run = process(src, dst, user=user, localize=a.localize, tz_file=a.tz_file,
                      tz_file_override=a.tz_file_override, **kw)
        print(f"  {run['n_days']} days {run['first_day']}..{run['last_day']}, "
              f"{len(run['files'])} files, {run['seconds_total']} s, peak {run['peak_rss_mb_process']} MB",
              file=sys.stderr)
        for w in run["warnings"]:
            print("  warning:", w, file=sys.stderr)


if __name__ == "__main__":
    main()
