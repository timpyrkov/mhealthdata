# -*- coding: utf-8 -*-
"""
Platform-neutral writer: parsed export -> npz files, csv files and run.json.

A parsed export (HealthKit, Samsung, Fitbit) provides:

- ``platform``: "healthkit", "samsung", "fitbit"
- ``records``: track -> dict of numpy columns ``t0``, ``t1`` (int64 seconds), ``value``, ``src``
  for tracks steps, sleep, bpm, rhr, hrv, weight (and height)
- ``clocks``: track -> "UTC" or "Local" (the clock of ``t0``/``t1`` for minute tracks)
- ``sources``: list of dicts with at least ``source``, ``cls`` (mobile/wearable/mobapp), ``dev`` and ``n``
- ``tz_evidence``: list of ``(kind, {day ordinal: offset minutes})``, best first
- ``userdata``: dict (``dob``, ``sex``, ``height_cm`` …), ``warnings``: list, ``run_info``: dict
- ``workout_rows(idate, tz, tz_src)`` and ``day_places(idate, tz, tz_src, tz_file)``: callables or None
"""

import os
import csv
import json
import time
import datetime as dt

import numpy as np

from mhealthdata import grid, tz as tzm

MINUTE_TRACKS = ("steps", "sleep", "bpm")
DAILY_TRACKS = ("weight", "rhr", "hrv")
GROUPS = ("all", "mobile", "wearable", "mobapp")

WORKOUT_COLUMNS = ["start_utc", "end_utc", "start_local", "end_local", "tz_offset_min", "tz_src", "tz_name",
                   "type", "duration_min", "distance_m", "calories_kcal", "altitude_gain_m", "avg_hr", "max_hr",
                   "indoor", "temperature_c", "humidity_pct", "source", "device_class", "has_route",
                   "country", "city"]
LOCATION_COLUMNS = ["date", "tz_offset_min", "tz_src", "tz_name", "country", "city", "place_src"]


def load_device_map(device_map):
    """dict, JSON file path or None -> dict."""
    if isinstance(device_map, (str, os.PathLike)):
        with open(os.path.expanduser(str(device_map)), encoding="utf-8") as f:
            return json.load(f)
    return device_map or {}


def build_arrays(ex, tz_file=None, tz_file_override=False, names=None):
    """
    Day grid, daily tz track and a lazy generator of npz dicts (one per group and device).

    ``names`` (optional) limits the generator to these groups/devices; ``info["devices"]``
    always lists every available name.

    Returns
    -------
    (generator, dict)
        ``(name, data)`` pairs, and an info dict for ``run.json`` (key ``_tz`` holds
        ``(idate, tz, tz_src)`` and must be popped before writing).
    """
    info = {"warnings": list(ex.warnings)}
    t0 = [ex.records[k]["t0"] for k in MINUTE_TRACKS if len(ex.records[k]["t0"])]
    t1 = [ex.records[k]["t1"] for k in MINUTE_TRACKS if len(ex.records[k]["t1"])]
    if not t0:
        raise ValueError("No steps, sleep or heart-rate records in this export.")
    first = int(grid.seconds_to_ordinal(min(int(a.min()) for a in t0)))
    last = int(grid.seconds_to_ordinal(max(int(a.max()) - 1 for a in t1)))
    idate = grid.make_idate(first, last)
    info["first_day"] = dt.date.fromordinal(first).isoformat()
    info["last_day"] = dt.date.fromordinal(last).isoformat()
    info["n_days"] = len(idate)

    tz, tz_src = tzm.empty_tz(len(idate))
    for kind, values in ex.tz_evidence:
        tzm.set_evidence(tz, tz_src, idate, values, kind)
    if tz_file is not None:
        tzm.set_evidence(tz, tz_src, idate, tzm.load_tz_file(tz_file, idate), "file", override=tz_file_override)
    info["tz_days_by_source"] = {k: int((tz_src == v).sum()) for k, v in tzm.TZ_SRC.items()}
    info["_tz"] = (idate, tz.copy(), tz_src.copy())

    long_records = {k: int(((ex.records[k]["t1"] - ex.records[k]["t0"]) > 86400).sum()) for k in MINUTE_TRACKS}
    long_records = {k: v for k, v in long_records.items() if v}
    if long_records:
        info["warnings"].append(f"records longer than 24 h cut to 24 h: {long_records}")

    cls = np.array([s["cls"] for s in ex.sources] or [""], dtype=object)
    dev = np.array([s["dev"] for s in ex.sources] or [""], dtype=object)
    selections = {"all": cls != "skip"}
    for g in GROUPS[1:]:
        selections[g] = cls == g
    for d in sorted(set(dev[cls != "skip"]) - {""}):
        d2 = d + "_device" if d in selections else d
        if d2 != d:
            info["warnings"].append(f"device {d} renamed {d2} (clashes with a group name)")
        selections[d2] = (dev == d) & (cls != "skip")

    info["devices"] = list(selections)
    if names is not None:
        unknown = [n for n in names if n not in selections]
        if unknown:
            raise KeyError(f"unknown device {unknown}; available: {list(selections)}")
        selections = {n: selections[n] for n in names}

    u = ex.userdata
    common = {
        "idate": idate,
        "tz": tz,
        "tz_src": tz_src,
        "platform": np.str_(ex.platform),
        "dob": np.str_(u.get("dob") or ""),
        "sex": np.str_(u.get("sex") or ""),
        "height_cm": np.float32(u["height_cm"]) if u.get("height_cm") else np.float32(np.nan),
    }
    return _iter_arrays(ex, selections, common, idate, force=names is not None), info


def _iter_arrays(ex, selections, common, idate, force=False):
    for name, sel in selections.items():
        data = dict(common)
        data["device"] = np.str_(name)
        has = False
        for k in MINUTE_TRACKS:
            r = ex.records[k]
            m = sel[r["src"]] if len(r["src"]) else np.zeros(0, bool)
            x = grid.render(k, r["t0"][m], r["t1"][m], r["value"][m], r["src"][m], idate)
            data[k] = grid.to_uint8(x)
            data[k + "_clock"] = np.str_(ex.clocks.get(k, "UTC"))
            has |= bool(m.any())
        for k in DAILY_TRACKS:
            r = ex.records[k]
            m = sel[r["src"]] if len(r["src"]) else np.zeros(0, bool)
            data[k] = grid.to_uint8(grid.daily(r["t0"][m], r["value"][m], idate))
            has |= bool(m.any())
        if has or force or name in GROUPS:
            yield name, data


def write(ex, path, out_dir, user=None, localize=False, tz_file=None, tz_file_override=False, t_parse=None):
    """
    Write ``all/mobile/wearable/mobapp/<Device>.npz``, ``userdata.json``, ``weight.csv``,
    ``workouts.csv``, ``locations.csv`` and ``run.json`` into ``out_dir``.

    Returns
    -------
    dict
        Contents of ``run.json``.
    """
    import mhealthdata
    tstart = time.time() - (t_parse or 0)
    out_dir = os.path.expanduser(str(out_dir))
    if user is None:
        p = str(path).rstrip("/")
        user = os.path.basename(os.path.dirname(p) if os.path.isfile(p) else p)

    arrays, info = build_arrays(ex, tz_file, tz_file_override)
    idate, tz0, tz_src0 = info.pop("_tz")
    info.pop("devices")
    os.makedirs(out_dir, exist_ok=True)
    files = []
    tz_after = None
    for name, data in arrays:
        if localize:
            data = tzm.localize(data, tz_file=tz_file, tz_file_override=tz_file_override)
            if name == "all":
                tz_after = {k: int((data["tz_src"] == v).sum()) for k, v in tzm.TZ_SRC.items()}
        fname = name + ".npz"
        np.savez_compressed(os.path.join(out_dir, fname), **data)
        files.append(fname)
        del data

    u = dict(ex.userdata, user=user)
    keys = ("source", "device", "manufacturer", "model", "cls", "dev", "rule", "n")
    u["sources"] = [{k: s[k] for k in keys if k in s}
                    for s in sorted(ex.sources, key=lambda s: -sum(s.get("n", {}).values()))]
    with open(os.path.join(out_dir, "userdata.json"), "w", encoding="utf-8") as f:
        json.dump(u, f, indent=1, ensure_ascii=False, default=str)

    # full weight history, whatever the grid
    w = ex.records["weight"]
    order = np.argsort(w["t0"], kind="stable")
    with open(os.path.join(out_dir, "weight.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["time_utc", "weight_kg", "source", "class"])
        for i in order:
            s = ex.sources[w["src"][i]]
            wr.writerow([str(np.datetime64(int(w["t0"][i]), "s")).replace("T", " "),
                         f'{w["value"][i]:.2f}', s["source"], s["cls"]])

    # workouts and places, on the same tz as the npz files
    tz1, tz_src1 = tz0, tz_src0
    if localize:
        if tz_file is not None:
            tzm.set_evidence(tz1, tz_src1, idate, tzm.load_tz_file(tz_file, idate), "file",
                             override=tz_file_override)
        tz1, tz_src1 = tzm.fill_nearest(tz1, tz_src1)
    rows = ex.workout_rows(idate, tz1, tz_src1) if ex.workout_rows else []
    write_csv(os.path.join(out_dir, "workouts.csv"), rows, WORKOUT_COLUMNS)
    place = ex.day_places(idate, tz1, tz_src1, tz_file) if ex.day_places else {}
    write_csv(os.path.join(out_dir, "locations.csv"),
              location_rows(idate, tz1, tz_src1, place, guess=localize), LOCATION_COLUMNS)
    files += ["userdata.json", "weight.csv", "workouts.csv", "locations.csv", "run.json"]

    run = {
        "mhealthdata": mhealthdata.__version__,
        "platform": ex.platform,
        "input": os.path.abspath(os.path.expanduser(str(path))),
        "user": user,
        "localized": bool(localize),
        "tz_file": tz_file,
        "clocks": dict(ex.clocks),
        "records": {k: int(len(v["t0"])) for k, v in ex.records.items()},
    }
    run.update(ex.run_info)
    run.update({
        "seconds_parse": round(t_parse, 1) if t_parse is not None else None,
        "seconds_total": round(time.time() - tstart, 1),
        "peak_rss_mb_process": peak_rss_mb(),
        "files": files,
    })
    run.update(info)
    if localize:
        run["tz_days_by_source_after_localize"] = tz_after
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1, ensure_ascii=False, default=str)
    return run


def peak_rss_mb():
    """Peak resident memory of this process so far (MB)."""
    import sys
    try:
        import resource
    except ImportError:         # Windows
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 2 ** 20 if sys.platform == "darwin" else r / 2 ** 10)


def write_csv(fname, rows, columns):
    with open(fname, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def location_rows(idate, tz, tz_src, place, guess=False):
    """
    One row per grid day. ``place``: {row: (tz_name, country, city, source)}. With ``guess``, days
    without a place copy the nearest observed one and get ``place_src = guessed``.
    """
    names = {v: k for k, v in tzm.TZ_SRC.items()}
    n = len(idate)
    near = None
    if guess and place:
        known = np.zeros(n, bool)
        known[list(place)] = True
        near = tzm.nearest_known(known)
    rows = []
    for i in range(n):
        p, ps = place.get(i), None
        if p is not None:
            ps = p[3]
        elif near is not None:
            p, ps = place[int(near[i])], "guessed"
        rows.append({
            "date": dt.date.fromordinal(int(idate[i])).isoformat(),
            "tz_offset_min": "" if np.isnan(tz[i]) else int(tz[i]),
            "tz_src": names[int(tz_src[i])],
            "tz_name": (p[0] or "") if p else "",
            "country": (p[1] or "") if p else "",
            "city": (p[2] or "") if p else "",
            "place_src": ps or "",
        })
    return rows
