Scripts
=======

A clone of the repository includes one command-line script per job: read one export, plot one npz, or shift one npz onto local time. The files are in `scripts/ <https://github.com/timpyrkov/mhealthdata/tree/master/scripts>`_ on GitHub. Run them from that clone, with ``mhealthdata`` installed in the same Python. Each script prints an example and its defaults with ``-h``. :doc:`examples` runs them on one sample week and shows the figures.


Reading an export
-----------------

::

	python scripts/parse_my_fitbit.py -i MyFitbitData.zip -o out
	python scripts/parse_my_applehealth.py -i export.zip -o out
	python scripts/parse_my_samsunghealth.py -i samsunghealth.zip -o out
	python scripts/parse_my_googlehealth.py -i takeout.zip -o out

``-i`` is the export zip, or a folder that holds one. For Google Health it is a Takeout zip. ``-o`` is the folder for the npz files. The folder holds the same files as ``python -m mhealthdata``: ``All.npz``, ``Mobile.npz``, ``Wearable.npz``, ``Mobapp.npz``, and one npz per device.

- ``-l`` puts every track on local time. Days still unknown take the nearest observed offset. Default: off.
- ``-u`` reads a time-zone file (``motionscope_locations_v1`` JSON) and uses its offset on every day the file covers. Default: none.
- ``-q`` hides the progress bar. Apple Health and Google Health draw one. Default: off.
- ``--uint16`` stores steps, bpm, rhr, hrv, and weight as uint16 (0-65535) instead of uint8 (0-255). Sleep stays uint8. Default: off.


Plotting
--------

``show_my_data.py`` needs Matplotlib (``pip install matplotlib``).

::

	python scripts/show_my_data.py -i Wearable.npz
	python scripts/show_my_data.py -i Wearable.npz -w 6 -f 2020-01-01 -t 2024-12-31 -s -o plots
	python scripts/show_my_data.py -i Wearable.npz -d 2022-05-20

With no ``-w`` and no ``-d``, it writes ``<stem>.png`` in the current directory: four panels for the whole date range (daily steps, sleep hours, mean heart rate, and the time-zone offset). ``-o`` is the folder for the png files. Default: the current directory. ``-f`` and ``-t`` apply only with ``-w``.

- ``-w`` draws weeks, an integer from 1 to 18 per image. ``-w`` alone is 18. Each week draws steps, heart rate, and sleep on the same axes. The grid, figure size, and resolution follow how many weeks are on that image. The file name is ``<stem>_<monday>.png``. Default: 18 when ``-w`` is set.
- ``-d`` draws that one day the same way, on a 24-hour axis. The file name is ``<stem>_<date>.png``. Default: none. ``-d`` and ``-w`` together stop the script.
- ``-f`` is the first day included (``YYYY-MM-DD``). ``-f none`` or ``-f all`` starts at the file. Default: ``2027-01-01``, so ``-w`` on data from 2026 and earlier writes no images.
- ``-t`` is the last day included. ``-t none`` or ``-t all`` runs to the end of the file. Default: none.
- A week is kept whole: it starts on Monday and ends on Sunday, so a mid-week ``-f`` or ``-t`` still draws the days around it that fall in that week. Only weeks already in the npz are drawn.
- ``-s`` draws sleep as stages on the weekly figure. On the whole-range figure, awake minutes stay out of the sleep-duration panel. Default: off, so sleep is one band and awake counts toward duration.
- ``-n`` reads a csv of ``start,end`` minute indexes and, on a weekly or day figure, draws a blue-violet circle at each start and a blue-green circle at each end, both at height 50. A start before the file and an end past the file are drawn at the wrapped minute. Default: none.

Colours are fixed in the script: steps dark green, sleep violet, heart rate light red, time zone orange. Sleep stages run from purple (deep) to blue (awake).


Clock alignment
---------------

::

	python scripts/align_to_local_clock.py -i Wearable.npz
	python scripts/align_to_local_clock.py -i Wearable.npz -o Wearable_local.npz -u locations.json
	python scripts/align_to_utc_clock.py -i fitbit.npz -o out/ -p Fitbit -b steps
	python scripts/align_to_local_clock.py -i FITBIT0001.npz -o aligned/ -p Fitbit -c Local -b steps

``align_to_local_clock.py`` and ``align_to_utc_clock.py`` write a copy of one npz with steps, sleep, and bpm all on one clock: Local or UTC. Other arrays are copied as they are. ``-o`` is a file, or an existing folder that gets the input's name. With no ``-o``, the copy is the input name with ``_loc`` or ``_utc`` before the extension. The input is never overwritten.

- **Input clocks.** ``--steps-clock``, ``--sleep-clock``, ``--bpm-clock`` win, then ``-c`` (all three), then ``-p`` (the platform's raw layout), then the file's metadata. ``-p`` is one of Fitbit (steps UTC, sleep Local, bpm UTC), SamsungHealth (steps Local, sleep and bpm UTC), AppleHealth and GoogleHealth (all UTC). Default: metadata only.
- **Daily offset.** A track on the other clock moves by ``tz``: from ``-u`` on the days that file covers, then the file's own ``tz``, then ``tz_fix`` comparing the UTC and Local tracks (``tz_src`` 5). Days still unknown take the nearest known day (``tz_src`` 7). When every track shares one clock and the file has no ``tz``, only ``-u`` can say where local time is, so the file is refused.
- **Baseline.** ``-b`` is the track that never moves. It must already be on the target clock. Default: the first of steps, bpm, sleep on that clock.
- **Drift check.** Once all tracks share the target clock, sleep is checked against steps and heart rate. A run of days moves only when ``tz_fix`` confidently prefers a shift to none: sleep moves when the baseline is steps or bpm, steps and bpm move when it is sleep. ``--no-drift`` turns it off.
- **Output.** Every clock in metadata becomes the target, and ``platform`` is set when known. Each track that could move gets ``<track>_shift``: int16 minutes it was moved on each day. A drift-checked track also gets ``<track>_shift_conf`` (NaN = no evidence). ``tz`` and ``tz_src`` are written when they were used.

One line per file is printed, so a folder runs with ``xargs``::

	find dailynpz -name '*.npz' | xargs -P 8 -I{} python scripts/align_to_local_clock.py -i {} -o aligned/ -p Fitbit -c Local -b steps


Walking and running cadence
---------------------------

``find_my_cadence.py`` needs SciPy, and Matplotlib for ``-s``.

::

	python scripts/find_my_cadence.py -i Wearable.npz -s
	python scripts/find_my_cadence.py -i dailynpz -o cadence.csv --impute-run

This finds the typical walking and running cadence (steps/min) from minute step counts: one person printed (and plotted with ``-s``), or a folder of npz files written to a csv. :doc:`cadence` describes the input rules, the algorithm, its validation, and every option.


Sleep timing
------------

::

	python scripts/find_my_sleep_timing.py -i Wearable.npz

This prints the average go-to-sleep time, wake-up time and sleep duration (each with its standard deviation) from the ``sleep`` array of one npz, averaging times of day correctly across midnight. :doc:`sleep_timing` will describe it in detail.
