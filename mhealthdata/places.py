# -*- coding: utf-8 -*-
"""
Places without coordinates in the output (PLAN §3f).

- zone name -> (country code, city) from the tz database ``zone.tab``
- GPS point -> zone name (optional ``timezonefinder``) and country/city
  (optional ``reverse_geocoder``); both work offline
- GPX route -> median point and start time

Raw coordinates are only used in memory and never written.
"""

import io
import os
import contextlib

import numpy as np
from lxml import etree

_zone_tab = None


def _load_zone_tab():
    global _zone_tab
    if _zone_tab is not None:
        return _zone_tab
    _zone_tab = {}
    paths = []
    try:
        import tzdata
        paths.append(os.path.join(os.path.dirname(tzdata.__file__), "zoneinfo", "zone.tab"))
    except ImportError:
        pass
    paths += ["/usr/share/zoneinfo/zone.tab", "/usr/share/zoneinfo/zone1970.tab"]
    for p in paths:
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if line.startswith("#"):
                        continue
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 3:
                        _zone_tab.setdefault(parts[2], parts[0].split(",")[0])
            break
    return _zone_tab


def zone_place(zone):
    """'Europe/Madrid' -> ('ES', 'Madrid'); unknown -> (None, None)."""
    if not zone:
        return None, None
    cc = _load_zone_tab().get(zone)
    city = zone.rsplit("/", 1)[-1].replace("_", " ") if "/" in zone else None
    return cc, city


def gps_available():
    try:
        import timezonefinder  # noqa: F401
        return True
    except ImportError:
        return False


_tf = None


def gps_zone(lat, lon):
    """Zone name at a point, or None without ``timezonefinder``."""
    global _tf
    if _tf is None:
        try:
            from timezonefinder import TimezoneFinder
        except ImportError:
            return None
        _tf = TimezoneFinder()
    return _tf.timezone_at(lat=float(lat), lng=float(lon))


def gps_places(points):
    """
    [(lat, lon), …] -> [(country code, city), …] with ``reverse_geocoder``
    (nearest GeoNames place with population > 1000); (None, None) without it.
    """
    if not points:
        return []
    try:
        import reverse_geocoder as rg
    except ImportError:
        return [(None, None)] * len(points)
    with contextlib.redirect_stdout(io.StringIO()):
        res = rg.search([(float(a), float(b)) for a, b in points], mode=1)
    return [(r.get("cc") or None, r.get("name") or None) for r in res]


def gpx_summary(fh):
    """
    Median point and first time of a GPX track.

    Returns
    -------
    dict or None
        ``lat``, ``lon`` (median of track points), ``time`` (first point, ISO UTC), ``n`` points.
    """
    lat, lon, t = [], [], None
    for _, el in etree.iterparse(fh, events=("end",), tag="{*}trkpt", recover=True,
                                 load_dtd=False, resolve_entities=False):
        try:
            lat.append(float(el.get("lat")))
            lon.append(float(el.get("lon")))
        except (TypeError, ValueError):
            pass
        if t is None:
            for c in el:
                if etree.QName(c).localname == "time":
                    t = c.text
        el.clear()
    if not lat:
        return None
    return {"lat": float(np.median(lat)), "lon": float(np.median(lon)), "time": t, "n": len(lat)}
