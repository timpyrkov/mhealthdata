# -*- coding: utf-8 -*-
"""
Export readers: zip access, place lookup, and one loader class per platform.

>>> import mhealthdata
>>> wd = mhealthdata.AppleHealthLoader("~/Downloads/export.zip")
>>> wd.devices
['All', 'Mobile', 'Wearable', 'Mobapp', 'iPhone', 'Apple_Watch']
>>> data = wd.get_device_data("Wearable", localize=True)
>>> wd.save("~/out")                     # same files as the command line

The export is parsed once, in the constructor; arrays are built on request.
"""

import contextlib
import io
import os
import time
import zipfile

import numpy as np
from lxml import etree

from mhealthdata import export, tz as tzm

__all__ = ["Archive", "AppleHealthLoader", "SamsungHealthLoader", "FitbitLoader", "GoogleHealthLoader",
           "get_sleep_dict", "get_tz_src_dict",
           "zone_place", "gps_available", "gps_zone", "gps_places", "gpx_summary"]


class Archive:
    """Uniform read access to a zip or an extracted folder.

    Parameters
    ----------
    path : str
        Zip path or directory. See :meth:`__init__`.
    """

    def __init__(self, path):
        """Open a zip, or a folder of export files.

        A folder that holds a single zip, and no csv files, is opened as that zip.
        A folder that holds a single subfolder, and no csv or zip, is opened as that subfolder.

        Parameters
        ----------
        path : str
            Zip path or directory.
        """
        path = os.path.expanduser(str(path))
        if os.path.isdir(path):
            zips = sorted(f for f in os.listdir(path) if f.lower().endswith(".zip") and not f.startswith("."))
            csvs = [f for f in os.listdir(path) if f.endswith(".csv")]
            subs = [f for f in os.listdir(path) if os.path.isdir(os.path.join(path, f))]
            if not csvs and len(zips) == 1:
                path = os.path.join(path, zips[0])
            elif not csvs and not zips and len(subs) == 1:
                path = os.path.join(path, subs[0])
        self.path = path
        if os.path.isdir(path):
            self.zf = None
            self.names = []
            for root, _, files in os.walk(path):
                for f in files:
                    self.names.append(os.path.relpath(os.path.join(root, f), path).replace(os.sep, "/"))
        else:
            self.zf = zipfile.ZipFile(path)
            self.names = [n for n in self.zf.namelist() if not n.endswith("/")]
        self.base = {}
        for n in self.names:
            self.base.setdefault(n.rsplit("/", 1)[-1], n)

    def read(self, name):
        """Bytes of one member.

        Parameters
        ----------
        name : str
            Path inside the zip or folder.

        Returns
        -------
        bytes
        """
        if self.zf is not None:
            return self.zf.read(name)
        with open(os.path.join(self.path, name.replace("/", os.sep)), "rb") as f:
            return f.read()

    def close(self):
        """Close the zip when the export was opened from one.

        Returns
        -------
        None
        """
        if self.zf is not None:
            self.zf.close()


# Places: zone name or GPS point -> country/city. Coordinates stay in memory.
_zone_tab = None


def _load_zone_tab():
    """Zone name to country code, from the tzdata zone table. Loaded once."""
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
    """'Europe/Madrid' -> ('ES', 'Madrid'); unknown -> (None, None).

    Parameters
    ----------
    zone : str
        IANA zone name, such as ``Europe/Madrid``.

    Returns
    -------
    tuple
        ``(country code, city)``. Unknown zones give ``(None, None)``.
    """
    if not zone:
        return None, None
    cc = _load_zone_tab().get(zone)
    city = zone.rsplit("/", 1)[-1].replace("_", " ") if "/" in zone else None
    return cc, city


def gps_available():
    """Whether ``timezonefinder`` can be imported.

    Returns
    -------
    bool
    """
    try:
        import timezonefinder  # noqa: F401
        return True
    except ImportError:
        return False


_tf = None


def gps_zone(lat, lon):
    """Zone name at a point, or None without ``timezonefinder``.

    Parameters
    ----------
    lat, lon : float
        WGS84 point.

    Returns
    -------
    str or None
        IANA zone name, or None when ``timezonefinder`` is not installed.
    """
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

    Parameters
    ----------
    points : sequence of (float, float)
        ``(lat, lon)`` pairs.

    Returns
    -------
    list of tuple
        ``(country code, city)`` for each point, or ``(None, None)`` when
        ``reverse_geocoder`` is not installed.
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


    Parameters
    ----------
    fh
        Open GPX file, binary or text.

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


class _Loader:
    """
    Common part of the platform loaders.

    Attributes
    ----------
    path : str
        Input export (zip or folder).
    platform : str
        "applehealth", "samsunghealth", "fitbit" or "googlehealth".
    clocks : dict
        Track -> "UTC" or "Local", the clock of the raw data (before ``localize``).
    userdata : dict
        ``dob``, ``sex``, ``height_cm`` and a few other non-identifying fields.
    sources : list of dict
        Every data source with its class (mobile / wearable / mobapp / skip) and device name.
    warnings : list of str
        Problems found while reading.
    """

    platform = None

    def __init__(self, path, progress=False, **kw):
        """Parse the export once and remember how long that took."""
        self.path = os.path.expanduser(str(path))
        t = time.time()
        self._ex = self._read(self.path, progress=progress, **kw)
        self._t_parse = time.time() - t
        self._devices = None

    def _read(self, path, progress=False, **kw):
        """Read the export. Each platform loader implements this."""
        raise NotImplementedError

    @property
    def clocks(self):
        """Clock of each raw track, before localize.

        Returns
        -------
        dict
            Track name -> ``"UTC"`` or ``"Local"``.
        """
        return dict(self._ex.clocks)

    @property
    def userdata(self):
        """Birth date, sex, height, and the other non-identifying fields.

        Returns
        -------
        dict
        """
        return dict(self._ex.userdata)

    @property
    def sources(self):
        """One dict per data source, including its device class and name.

        Returns
        -------
        list of dict
        """
        return list(self._ex.sources)

    @property
    def warnings(self):
        """Problems found while reading the export.

        Returns
        -------
        list of str
        """
        return list(self._ex.warnings)

    @property
    def devices(self):
        """
        Names accepted by :meth:`get_device_data`: the groups ``All``, ``Mobile``, ``Wearable``,
        ``Mobapp``, then one name per device that has data.

        Returns
        -------
        list of str
            ``All``, ``Mobile``, ``Wearable``, ``Mobapp``, then one name per device that has data.
        """
        if self._devices is None:
            arrays, info = export.build_arrays(self._ex)
            self._devices = list(info["devices"])
            arrays.close()
        return list(self._devices)

    def get_device_data(self, device="All", localize=False, tz_file=None, dtype="uint8"):
        """
        Minute-wise and daily arrays of one group or device, as stored in an npz file.

        Parameters
        ----------
        device : str, default "All"
            One of :attr:`devices`.
        localize : bool, default False
            Put every track on local time, after tz_fix has filled the daily
            offsets. Days that are still unknown take the nearest observed day
            and get ``tz_src = 7`` (guessed).
        tz_file : str, optional
            ``motionscope_locations_v1`` time-zone file. On the days it covers, its
            offset replaces whatever the export observed.
        dtype : {"uint8", "uint16"}, default "uint8"
            Type of ``steps``, ``bpm``, ``rhr``, ``hrv`` and ``weight``; values are rounded and
            clipped to 0-255 or 0-65535. ``sleep`` (stage codes 0-7) is always uint8.

        Returns
        -------
        dict
            ``idate``, then only the tracks this device has (``steps``, ``sleep``, ``bpm``,
            ``rhr``, ``hrv``, ``weight``, ``workout``, ``location``), then ``tz`` and ``tz_src``
            when any day has an offset, then ``metadata``. ``workout`` is int16 minutes past
            midnight, -1 on days with no workout; walks are left out. ``location`` is a zone name
            such as ``Europe/Madrid``, ``""`` when that day has none. ``tz`` is int16 minutes,
            local minus UTC, and -1 on a day with no offset. 0 means no data on the other tracks.
        """
        if device not in self.devices:
            raise KeyError(f"Wrong device {device!r}. Valid devices: {self.devices}")
        arrays, _ = export.build_arrays(self._ex, tz_file, names=[device], dtype=dtype)
        _, data = next(arrays)
        # build_arrays has already run tz_fix. -l only shifts UTC tracks by that tz.
        if localize:
            data = tzm.localize(data, tz_file=tz_file)
        return data

    def save_device_npz(self, output_file, device="All", **kw):
        """Save :meth:`get_device_data` to a compressed npz file; keyword arguments are passed on.

        Parameters
        ----------
        output_file : str
            Path of the npz file.
        device : str, default "All"
            One of :attr:`devices`.
        **kw
            Passed on to :meth:`get_device_data` (``localize``, ``tz_file``, ``dtype``).

        Returns
        -------
        None
        """
        export.save_npz(os.path.expanduser(str(output_file)), self.get_device_data(device, **kw))

    def save(self, out_dir, user=None, localize=False, tz_file=None, dtype="uint8"):
        """
        Write one ``.npz`` per group and device into ``out_dir``, as ``python -m mhealthdata`` does.


        Parameters
        ----------
        out_dir : str
            Folder for the npz files.
        user : str, optional
            Name recorded in the summary.
        localize : bool, default False
            Put every track on local time.
        tz_file : str, optional
            ``motionscope_locations_v1`` file.
        dtype : {"uint8", "uint16"}, default "uint8"
            Type of ``steps``, ``bpm``, ``rhr``, ``hrv`` and ``weight``; see :meth:`get_device_data`.

        Returns
        -------
        dict
            A summary of the run (not written to disk).
        """
        return export.write(self._ex, self.path, out_dir, user=user, localize=localize, tz_file=tz_file,
                            t_parse=self._t_parse, dtype=dtype)

    def __repr__(self):
        """The class name and the export path."""
        return f"{type(self).__name__}({self.path!r})"


class AppleHealthLoader(_Loader):
    """
    Apple Health export, read straight from ``export.zip`` (or a folder holding the zip
    or ``export.xml``). Raw clocks: all tracks UTC.

    Parameters
    ----------
    path : str
        Export zip or folder.
    device_map : dict or str, optional
        Source name -> class (or ``[class, device]``); a dict or a JSON file.
    progress : bool, default False
        Show a progress bar while parsing.
    """

    platform = "applehealth"

    def _read(self, path, progress=False, device_map=None):
        """Parse the Apple Health export, its routes, and its device classes."""
        from mhealthdata import applehealth
        ex = applehealth.parse_export(path, progress=progress)
        n_routes = applehealth.read_routes(path, ex)
        ex.device_map = export.load_device_map(device_map)
        applehealth.classify_sources(ex.sources, ex.device_map)
        applehealth.prepare(ex)
        ex.run_info.update(workouts=len(ex.workouts), workout_routes=n_routes, gps_lookup=gps_available())
        return ex


class SamsungHealthLoader(_Loader):
    """
    Samsung Health export (zip or the unzipped ``samsunghealth_<user>_<time>`` folder).
    Raw clocks: steps local, sleep and bpm UTC. Missing daily offsets are filled
    from the wearable minute tracks when that group has any, and from All otherwise.

    Parameters
    ----------
    path : str
        Zip or the unzipped folder.
    progress : bool, default False
        Accepted for the shared constructor. This reader does not draw a bar.
    """

    platform = "samsunghealth"

    def _read(self, path, progress=False):
        """Parse the Samsung Health export."""
        from mhealthdata import samsunghealth
        ex = samsunghealth.parse_export(path)
        samsunghealth.prepare(ex)
        return ex


class GoogleHealthLoader(_Loader):
    """
    Google Health Takeout (formerly Google Fit), zip or folder. Raw clocks: steps,
    sleep and bpm are UTC. Daily offsets come from the stamp on sleep stages and
    exercises, then from workout GPS. Older sleep sessions stamped ``+00:00`` are
    local times and are shifted with a nearby stamp.

    Parameters
    ----------
    path : str
        Takeout zip or folder.
    progress : bool, default False
        Show a progress bar while reading.
    """

    platform = "googlehealth"

    def _read(self, path, progress=False):
        """Parse the Google Health Takeout."""
        from mhealthdata import googlehealth
        ex = googlehealth.parse_export(path, progress=progress)
        googlehealth.prepare(ex)
        return ex


class FitbitLoader(_Loader):
    """
    Fitbit export (``MyFitbitData.zip`` or its folder). Raw clocks: steps and bpm UTC,
    sleep local. Missing daily offsets are filled by lining those tracks up, using
    the wearable group when it has data and All otherwise.

    Parameters
    ----------
    path : str
        ``MyFitbitData`` zip or its folder.
    progress : bool, default False
        Accepted for the shared constructor. This reader does not draw a bar.
    """

    platform = "fitbit"

    def _read(self, path, progress=False):
        """Parse the Fitbit export."""
        from mhealthdata import fitbit
        ex = fitbit.parse_export(path)
        fitbit.prepare(ex)
        return ex


def get_sleep_dict():
    """Code in the ``sleep`` array -> stage name.

    Returns
    -------
    dict
        Integer code to ``none``, ``awake``, ``in_bed``, ``rem``, ``restless``,
        ``light``, ``asleep``, or ``deep``.
    """
    return {
        0: "none",
        1: "awake",
        2: "in_bed",
        3: "rem",
        4: "restless",
        5: "light",
        6: "asleep",
        7: "deep",
    }


def get_tz_src_dict():
    """Code in the ``tz_src`` array -> where that day's offset came from.

    Returns
    -------
    dict
        Integer code to ``none``, ``record``, ``tag``, ``gps``, ``export``,
        ``aligned``, ``file``, or ``guessed``.
    """
    return {v: k for k, v in tzm.TZ_SRC.items()}


def _load(path, **kw):
    """Open an export of any supported platform, detected from its contents."""
    from mhealthdata import applehealth, samsunghealth, fitbit, googlehealth
    p = os.path.expanduser(str(path))
    if samsunghealth.is_samsunghealth_export(p):
        return SamsungHealthLoader(p, **kw)
    if fitbit.is_fitbit_export(p):
        return FitbitLoader(p, **kw)
    if googlehealth.is_googlehealth_export(p):
        return GoogleHealthLoader(p, **kw)
    try:
        applehealth.find_export_xml(p)
    except (FileNotFoundError, ValueError, OSError):
        raise ValueError(f"{path}: no Apple Health, Samsung Health, Fitbit or Google Health export found") from None
    return AppleHealthLoader(p, **kw)
