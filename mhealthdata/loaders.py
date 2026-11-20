# -*- coding: utf-8 -*-
"""
Python API on top of the streaming readers: one class per platform.

>>> import mhealthdata
>>> wd = mhealthdata.HealthkitLoader("~/Downloads/export.zip")
>>> wd.devices
['all', 'mobile', 'wearable', 'mobapp', 'iPhone', 'Apple_Watch']
>>> data = wd.get_device_data("wearable", localize=True)
>>> wd.save("~/out")                     # same files as the command line

The export is parsed once, in the constructor; arrays are built on request.
"""

import os
import time

from mhealthdata import export, tz as tzm

__all__ = ["HealthkitLoader", "ShealthLoader", "SHealthLoader", "FitbitLoader", "load"]


class _Loader:
    """
    Common part of the platform loaders.

    Attributes
    ----------
    path : str
        Input export (zip or folder).
    platform : str
        "healthkit", "samsung" or "fitbit".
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
        self.path = os.path.expanduser(str(path))
        t = time.time()
        self._ex = self._read(self.path, progress=progress, **kw)
        self._t_parse = time.time() - t
        self._devices = None

    def _read(self, path, progress=False, **kw):
        raise NotImplementedError

    @property
    def clocks(self):
        return dict(self._ex.clocks)

    @property
    def userdata(self):
        return dict(self._ex.userdata)

    @property
    def sources(self):
        return list(self._ex.sources)

    @property
    def warnings(self):
        return list(self._ex.warnings)

    @property
    def devices(self):
        """
        Names accepted by :meth:`get_device_data`: the groups ``all``, ``mobile``, ``wearable``,
        ``mobapp``, then one name per device that has data.
        """
        if self._devices is None:
            arrays, info = export.build_arrays(self._ex)
            names = info["devices"]
            arrays.close()
            # keep groups, plus devices that own at least one record
            used = set()
            for k in export.MINUTE_TRACKS + export.DAILY_TRACKS:
                used.update(int(i) for i in set(self._ex.records[k]["src"].tolist()))
            devs = {self._ex.sources[i]["dev"] for i in used if self._ex.sources[i]["cls"] != "skip"}
            self._devices = [n for n in names
                             if n in export.GROUPS or n in devs or n.removesuffix("_device") in devs]
        return list(self._devices)

    def get_device_data(self, device="all", localize=False, tz_file=None, tz_file_override=False):
        """
        Minute-wise and daily arrays of one group or device, as stored in an npz file.

        Parameters
        ----------
        device : str, default "all"
            One of :attr:`devices`.
        localize : bool, default False
            Put every track on local time; days without time-zone evidence take the
            nearest observed day's offset and get ``tz_src = 7`` (guessed).
        tz_file : str, optional
            ``motionscope_locations_v1`` time-zone file; fills unknown days.
        tz_file_override : bool, default False
            Let ``tz_file`` replace observed days too.

        Returns
        -------
        dict
            ``idate`` (N,) ordinal days, ``steps``/``sleep``/``bpm`` (N, 1440) uint8,
            ``weight``/``rhr``/``hrv`` (N,) uint8, ``tz`` (N,) minutes or NaN, ``tz_src`` (N,),
            ``<track>_clock`` "UTC"/"Local", plus ``platform``, ``device``, ``dob``, ``sex``, ``height_cm``.
            0 means no data.
        """
        if device not in self.devices:
            raise KeyError(f"Wrong device {device!r}. Valid devices: {self.devices}")
        arrays, _ = export.build_arrays(self._ex, tz_file, tz_file_override, names=[device])
        _, data = next(arrays)
        if localize:
            data = tzm.localize(data, tz_file=tz_file, tz_file_override=tz_file_override)
        return data

    def save_device_npz(self, output_file, device="all", **kw):
        """Save :meth:`get_device_data` to a compressed npz file; keyword arguments are passed on."""
        import numpy as np
        np.savez_compressed(os.path.expanduser(str(output_file)), **self.get_device_data(device, **kw))

    def save(self, out_dir, user=None, localize=False, tz_file=None, tz_file_override=False):
        """
        Write the full output set (all groups and devices, csv files, ``run.json``) into ``out_dir``,
        as ``python -m mhealthdata`` does.

        Returns
        -------
        dict
            Contents of ``run.json``.
        """
        return export.write(self._ex, self.path, out_dir, user=user, localize=localize, tz_file=tz_file,
                            tz_file_override=tz_file_override, t_parse=self._t_parse)

    def __repr__(self):
        return f"{type(self).__name__}({self.path!r})"


class HealthkitLoader(_Loader):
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

    platform = "healthkit"

    def _read(self, path, progress=False, device_map=None):
        from mhealthdata import healthkit, places
        hk = healthkit.parse_export(path, progress=progress)
        n_routes = healthkit.read_routes(path, hk)
        hk.device_map = export.load_device_map(device_map)
        healthkit.classify_sources(hk.sources, hk.device_map)
        healthkit.prepare(hk)
        hk.run_info.update(workouts=len(hk.workouts), workout_routes=n_routes, gps_lookup=places.gps_available())
        return hk


class ShealthLoader(_Loader):
    """
    Samsung Health export (zip or the unzipped ``samsunghealth_<user>_<time>`` folder).
    Raw clocks: steps local, sleep and bpm UTC.
    """

    platform = "samsung"

    def _read(self, path, progress=False):
        from mhealthdata import samsung
        ex = samsung.parse_export(path)
        samsung.prepare(ex)
        return ex


SHealthLoader = ShealthLoader


class FitbitLoader(_Loader):
    """
    Fitbit export (``MyFitbitData.zip`` or its folder). Raw clocks: steps and bpm UTC,
    sleep local; the time zone of each night is found by aligning the two.
    """

    platform = "fitbit"

    def _read(self, path, progress=False):
        from mhealthdata import fitbit
        ex = fitbit.parse_export(path)
        fitbit.prepare(ex)
        return ex


def load(path, **kw):
    """Open an export of any supported platform, detected from its contents."""
    from mhealthdata import healthkit, samsung, fitbit
    p = os.path.expanduser(str(path))
    if samsung.is_samsung_export(p):
        return ShealthLoader(p, **kw)
    if fitbit.is_fitbit_export(p):
        return FitbitLoader(p, **kw)
    try:
        healthkit.find_export_xml(p)
    except (FileNotFoundError, ValueError, OSError):
        raise ValueError(f"{path}: no Apple Health, Samsung Health or Fitbit export found") from None
    return HealthkitLoader(p, **kw)
