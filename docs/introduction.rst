
mHealthData - Wearable health data to NumPy
===========================================

Motivation
----------

.. image:: img/figures.png

Wearable devices are best fit to continuously monitor physiological parameters and provide unique means to measure recovery ability due to their high sampling rate.

For example, a study `Pyrkov T.V. et al., Nat Comms 12, 2765 (2021) <https://www.nature.com/articles/s41467-021-23014-1>`_ found an age-related decline in recovery rate (A) based on analysis of blood samples and physical activity measured by consumer-grade wearable devices. The loss of dynamic stability schematically shown in (B) may provide an explanation to the age-related growth of morbidity and mortality rates.

``mHealthData`` is a tool to convert various data formats of smartphone health apps to NumPy arrays to facilitate data analysis and research.

Features
--------
- Reads the data exports of ``Apple Health``, ``Samsung Health`` and ``Fitbit`` straight from the zip
- Streams the XML, so a 2.4 GB Apple Health export fits in under 1 GB of RAM
- Resamples to per-minute and per-day numpy arrays on one week-aligned day grid:

    - (N days x 1440 minutes) for ``steps``, ``sleep``, and ``bpm``
    - (N days) for ``weight``, ``rhr``, and ``hrv``

- Device-centric: arrays for all devices, for phones, for wearables, for apps, and for each device
- Every track says whether it is on ``UTC`` or ``Local`` time; a daily ``tz`` track gives the offset and its source;
  ``localize`` puts everything on local time
- Workouts (``workouts.csv``) and per-day country/city (``locations.csv``), never raw coordinates


Installation
------------

::

	pip install mhealthdata
	pip install "mhealthdata[geo]"   # optional: GPS -> time zone and country/city


Quick start
-----------

**Command line**::

	python -m mhealthdata healthkit ~/Downloads/export.zip ~/out
	python -m mhealthdata samsung ~/Downloads/samsunghealth_user_20240720120000.zip ~/out
	python -m mhealthdata fitbit ~/Downloads/MyFitbitData.zip ~/out -l

``-l`` puts every track on local time. The output folder holds ``all.npz``, ``mobile.npz``, ``wearable.npz``,
``mobapp.npz``, one npz per device, ``userdata.json``, ``weight.csv``, ``workouts.csv``, ``locations.csv`` and ``run.json``.

**Python**::

	import mhealthdata

	wd = mhealthdata.load('~/Downloads/export.zip')   # or HealthkitLoader / ShealthLoader / FitbitLoader
	print(wd.devices)    # ['all', 'mobile', 'wearable', 'mobapp', 'iPhone', 'Apple_Watch', ...]
	data = wd.get_device_data('wearable', localize=True)
	wd.save('~/out')     # same files as the command line


Data Analysis and Visualization
-------------------------------

**Date range**::

	from datetime import date

	dates = [date.fromordinal(d) for d in data['idate']]   # ordinal days (January 1st of year 1 is day 1)
	print(f'Date range {dates[0]} - {dates[-1]}')

**Plot one day of data**::

	import matplotlib.pyplot as plt

	i = 9 # Day 10 has index 9
	plt.figure(figsize=(12,6), facecolor='white')
	plt.title(f'Date {dates[i]}')
	for k in ['sleep', 'bpm', 'steps']:
		plt.plot(data[k][i], label=f'{k} ({data[k + "_clock"]})')
	plt.legend()
	plt.show()

- Zero values indicate missing data (also not walking and not sleeping for ``steps`` and ``sleep``)
- The day grid is padded to full weeks (Monday through Sunday), so some days at the beginning and at the end may be empty
- ``steps_clock``, ``sleep_clock`` and ``bpm_clock`` are ``"UTC"`` or ``"Local"``; ``tz`` is the local - UTC offset in
  minutes per day (NaN = unknown) and ``tz_src`` says where it came from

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


