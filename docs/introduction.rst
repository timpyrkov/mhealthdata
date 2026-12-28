
mHealthData - Wearable health data to NumPy
===========================================

``mHealthData`` converts Fitbit, Apple Health, Samsung Health, and Google Health exports into week-aligned NumPy arrays, so steps, sleep, and heart rate from different devices can be analysed together.

Motivation
----------

.. image:: img/figures.png

Wearable devices are best fit to continuously monitor physiological parameters and provide unique means to measure recovery ability due to their high sampling rate.

For example, a study `Pyrkov T.V. et al., Nat Comms 12, 2765 (2021) <https://www.nature.com/articles/s41467-021-23014-1>`_ found an age-related decline in recovery rate (A) based on analysis of blood samples and physical activity measured by consumer-grade wearable devices. The loss of dynamic stability schematically shown in (B) may provide an explanation to the age-related growth of morbidity and mortality rates.

``mHealthData`` is a tool to convert various data formats of smartphone health apps to NumPy arrays to facilitate data analysis and research.

Features
--------
- Reads the data exports of ``Apple Health``, ``Samsung Health``, ``Fitbit`` and ``Google Health`` straight from the zip
- Streams the XML, so a 2.4 GB Apple Health export fits in under 1 GB of RAM
- Resamples to per-minute and per-day numpy arrays on one week-aligned day grid:

    - (N days x 1440 minutes) for ``steps``, ``sleep``, and ``bpm``
    - (N days) for ``weight``, ``rhr``, and ``hrv``

- Device-centric: arrays for all devices, for phones, for wearables, for apps, and for each device
- Every track says whether it is on ``UTC`` or ``Local`` time; a daily ``tz`` track gives the offset and its source;
  ``localize`` puts everything on local time
- Workouts and a daily zone name (``Europe/Madrid``) inside the npz, never raw coordinates


Installation
------------

::

	pip install mhealthdata
	pip install "mhealthdata[geo]"   # optional: GPS -> time zone and country/city


Quick start
-----------

**Command line**::

	python -m mhealthdata applehealth ~/Downloads/export.zip ~/out
	python -m mhealthdata samsunghealth ~/Downloads/samsunghealth_user_20240720120000.zip ~/out
	python -m mhealthdata fitbit ~/Downloads/MyFitbitData.zip ~/out -l
	python -m mhealthdata googlehealth ~/Downloads/takeout.zip ~/out -l

``-l`` puts every track on local time. ``--uint16`` stores steps, bpm, rhr, hrv, and weight as uint16 (0-65535)
instead of uint8 (0-255); sleep stays uint8. The output folder holds only ``.npz`` files: ``All.npz``, ``Mobile.npz``,
``Wearable.npz``, ``Mobapp.npz``, and one npz per device.

**Python**::

	import mhealthdata

	wd = mhealthdata.AppleHealthLoader('~/Downloads/export.zip')   # or SamsungHealthLoader / FitbitLoader / GoogleHealthLoader
	print(wd.devices)    # ['All', 'Mobile', 'Wearable', 'Mobapp', 'iPhone', 'Apple_Watch', ...]
	data = wd.get_device_data('Wearable', localize=True)
	wd.save('~/out')     # same files as the command line


Scripts
-------

A clone of the repository includes ``scripts/*_my_*.py`` for one export, for plotting an npz, and for shifting an npz onto local time. :doc:`examples` walks through one week: local time, interval edges, a day plot, a week plot, and sleep duration. :doc:`scripts` lists each flag. The files are in `scripts/ <https://github.com/timpyrkov/mhealthdata/tree/master/scripts>`_ on GitHub.


Data Analysis and Visualization
-------------------------------

**Date range**::

	from datetime import date

	dates = [date.fromordinal(d) for d in data['idate']]   # ordinal days (January 1st of year 1 is day 1)
	print(f'Date range {dates[0]} - {dates[-1]}')

**Plot one day of data**::

	import json
	import matplotlib.pyplot as plt

	meta = json.loads(str(data['metadata']))
	i = 9 # Day 10 has index 9
	plt.figure(figsize=(12,6), facecolor='white')
	plt.title(f'Date {dates[i]}')
	for k in ['sleep', 'bpm', 'steps']:
		plt.plot(data[k][i], label=f'{k} ({meta[k + "_clock"]})')
	plt.legend()
	plt.show()

- Zero values indicate missing data (also not walking and not sleeping for ``steps`` and ``sleep``)
- The day grid is padded to full weeks (Monday through Sunday), so some days at the beginning and at the end may be empty
- ``metadata`` is a JSON string. Its ``platform`` is ``AppleHealth``, ``SamsungHealth``, ``Fitbit``, or ``GoogleHealth``.
  Its clock labels are ``"UTC"`` or ``"Local"``; ``tz`` is the local - UTC offset in
  minutes per day (-1 = unknown) and ``tz_src`` says where it came from. ``location`` is a zone name per day
  (``Europe/Madrid``), or ``""`` when that day has none

**Data correlations**::

	from scipy.stats import pearsonr

	x = data['rhr']
	y = data['weight']

	# IMPORTANT: zero values indicate missing data and should be disregarded
	mask = (x > 0) & (y > 0)
	r, p = pearsonr(x[mask], y[mask])
	print(f'Correlation {r:.2f}, P-value {p:.2g}')

- Missing data are a real problem in wearable data analysis
- A study `Pyrkov T.V. et al., Nat Comms 12, 2765 (2021) <https://www.nature.com/articles/s41467-021-23014-1>`_ shows high consistency of recovery rates in quite different biological signals - physical activity measured by consumer wearable devices and laboratory blood cell counts. The typical recovery time is 1-2 weeks. The finding suggests it may be safe to use averaging windows or impute data gaps of several day length (though both affect noise and correlation and therefore should be used with caution).


Time zones
----------

- **Apple Health.** Steps, sleep, and bpm are UTC. The daily offset comes from time-zone tags on records, workout GPS, and the export's own offset.
- **Samsung Health.** Steps are local. Sleep and bpm are UTC. The offset is stamped on the records. Days still empty are filled from steps, sleep, and heart rate.
- **Fitbit.** Steps and bpm are UTC. Sleep is local. Every sleep episode of 3 hours or more is moved over every offset and scored: few steps inside it, a low and steady heart rate, a heart-rate drop at sleep onset and a rise at wake. One path of offsets is chosen for the whole record; a short trip is kept only when its days agree and win clearly. Steps against heart rate fills days without a long sleep.
- **Google Health.** Steps, sleep, and bpm are UTC. The offset is stamped on sleep stages and exercises. Workout GPS fills days the stamp missed. Older sleep sessions stamped ``+00:00`` keep a local clock face; those times are shifted with a nearby stamp and then stored as UTC.

The arrays keep that clock unless you pass ``-l`` or ``localize=True``. ``tz`` is -1 on a day with no evidence. Localizing moves every track to local time; a day that is still unknown takes the nearest observed offset and ``tz_src`` 7 (guessed). ``-u`` / ``--usetzfromfile`` replaces the offset on every day the file covers.

To put an existing npz on one clock, use ``scripts/align_to_local_clock.py`` or ``scripts/align_to_utc_clock.py`` (see :doc:`scripts`). They move tracks by ``tz``, or by the offset ``tz_fix`` finds between the UTC and Local tracks, and then check sleep against steps and heart rate.


Upgrading from 0.2.2
--------------------

- ``scripts/localize_my_data.py`` is now ``scripts/align_to_local_clock.py``. It also takes ``-p`` (platform), ``-c`` and ``--steps-clock`` / ``--sleep-clock`` / ``--bpm-clock`` (input clocks), and ``-b`` (baseline track). It now checks sleep against steps and heart rate after the move and writes ``<track>_shift`` arrays; ``--no-drift`` gives the old result.
- ``scripts/align_to_utc_clock.py`` is new: the same keys, with every track put on UTC.
- Fitbit and Samsung Health offsets are inferred from whole sleep episodes and chosen as one path per record, so ``tz`` can differ from 0.2.2 on some days. ``tz_fix`` takes ``"Auto"`` clocks (the default) and ``method="days"`` for the earlier day scores.
- An extracted export folder now loads on Windows the same as the zip.


Upgrading from 0.2.1
--------------------

- Apple Health and Samsung Health names now follow one pattern. The old names are gone:

  - ``HealthkitLoader`` -> ``AppleHealthLoader``, ``ShealthLoader`` -> ``SamsungHealthLoader``
  - modules ``mhealthdata.healthkit`` -> ``mhealthdata.applehealth``, ``mhealthdata.samsung`` -> ``mhealthdata.samsunghealth``
  - command line ``healthkit`` -> ``applehealth``, ``samsung`` -> ``samsunghealth``
  - ``platform`` in the npz ``metadata``: ``HealthKit`` -> ``AppleHealth`` (``SamsungHealth``, ``Fitbit``, ``GoogleHealth`` are unchanged)


Upgrading from 0.1
------------------

- ``FitbitLoader`` keeps its name; ``HealthkitLoader`` and ``ShealthLoader`` are now ``AppleHealthLoader`` and ``SamsungHealthLoader`` (see above). ``GoogleHealthLoader`` is new. Pass the export zip, or a folder that holds it. There is no ``load()``, no ``.df``, and no ``dataframes``.
- Device names are ``All``, ``Mobile``, ``Wearable``, ``Mobapp``, then one name per device. The old lowercase ``all`` / ``wearable`` keys are gone.
- Arrays stay on the export's own clock unless you pass ``-l`` or ``localize=True``. ``tz`` is int16 minutes, local minus UTC, and -1 on an unknown day. ``tz_src`` says where that value came from.
- ``mhealthdata[legacy]`` is no longer an install extra.


