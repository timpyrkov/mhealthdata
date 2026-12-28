Examples
========

The commands below use ``docs/example/sample.npz``, one Fitbit week already on local time: Monday 2018-10-22 through Sunday 2018-10-28. ``docs/example/reproduce.sh`` rebuilds the interval list and the three figures. Each script prints its own example and defaults with ``-h``. The flags are collected on the :doc:`scripts` page. The files live in `scripts/ <https://github.com/timpyrkov/mhealthdata/tree/master/scripts>`_ on GitHub.


Reading an export
-----------------

::

	python scripts/parse_my_fitbit.py -i MyFitbitData.zip -o out
	python scripts/parse_my_applehealth.py -i export.zip -o out
	python scripts/parse_my_samsunghealth.py -i samsunghealth.zip -o out
	python scripts/parse_my_googlehealth.py -i takeout.zip -o out

``-i`` is the export zip, or a folder that holds one. For Google Health it is a Takeout zip. ``-o`` is the folder for the npz files: ``All.npz``, ``Mobile.npz``, ``Wearable.npz``, ``Mobapp.npz``, and one npz per device.

- ``-l`` puts every track on local time. Days still unknown take the nearest observed offset.
- ``-u`` reads a time-zone file (``motionscope_locations_v1`` JSON) and uses its offset on every day the file covers.
- ``-q`` hides the progress bar. Apple Health and Google Health draw one.
- ``--uint16`` stores steps, bpm, rhr, hrv, and weight as uint16 (0-65535) instead of uint8 (0-255). Sleep stays uint8.


Local time
----------

::

	python scripts/align_to_local_clock.py -i Wearable.npz
	python scripts/align_to_local_clock.py -i Wearable.npz -o Wearable_local.npz -u locations.json

This writes a copy with steps, sleep, and bpm on local time (see the scripts page for ``align_to_utc_clock.py`` and every key). Other arrays are copied as they are. With no ``-o``, the copy is the input name with ``_loc`` before the extension, so ``Wearable.npz`` becomes ``Wearable_loc.npz``. Tracks already marked Local stay where they are. UTC tracks move by the daily ``tz`` in the file. Days still unknown take the nearest observed offset. ``-u`` replaces that offset on every day the file covers. The example week is already local, so the plots below start from ``sample.npz``.


Sleep intervals
---------------

A night usually starts before midnight and ends the next morning. A short wake in the middle would split that night if each recorded minute were kept on its own. ``find_intervals.py`` joins those minutes into bouts.

::

	python scripts/find_intervals.py -i docs/example/sample.npz -o docs/example/intervals.csv -t sleep --tol 60 --nmin 90 -l

The track has to cover a whole number of weeks. ``-t sleep`` keeps every recorded stage, awake and in bed included, and treats an empty minute as a gap. ``--tol 60`` fills a gap of up to 60 minutes, so a brief wake stays inside the night. ``--nmin 90`` keeps bouts of at least 90 minutes, including the afternoon nap on Thursday. ``-l`` pads two days from the track itself on each side, so the night that crosses the week boundary stays one interval. That interval may start before minute 0. The csv has two integer columns, start and end, and no header. The end index is exclusive.


One week
--------

::

	python scripts/show_my_data.py -i docs/example/sample.npz -w 1 -f all -n docs/example/intervals.csv -o docs/example

``-w 1`` draws this single week. ``-f all`` starts at the first day in the file. The default ``-f`` is 2027-01-01, which leaves a 2018 file with nothing to draw. ``-n`` draws a circle at height 50 for each interval edge: blue-violet at the start, blue-green at the end. A start before the file is drawn on the wrapped minute, so the Sunday evening circle is the onset of the bout that ends on Monday morning.

.. image:: example/weekly_plot.png
   :alt: One week with steps, heart rate, sleep, and interval start and end circles
   :width: 100%


One day
-------

::

	python scripts/show_my_data.py -i docs/example/sample.npz -d 2018-10-25 -s -n docs/example/intervals.csv -o docs/example

``-d`` draws that one day on a 24-hour axis, in the same colours as a week panel. ``-s`` splits sleep into stages. Thursday 25 October holds the end of the previous night, the afternoon nap, and the start of the next night. ``-d`` and ``-w`` together stop the script.

.. image:: example/daily_plot.png
   :alt: Thursday 25 October with sleep stages and interval circles
   :width: 100%


Sleep duration
--------------

Counting recorded minutes on the calendar date gives part of a night to the evening and the rest to the next morning. That split moves sleep between days. ``docs/example/calc_durations.py`` draws both totals for this week.

The naive bar counts minutes with a recorded stage on that date. An empty minute stays out, including a break of a few minutes inside a night. The corrected bar sums the length of every interval whose end falls on that date, and it keeps the minutes the tolerance filled. A start before the file still counts in full toward the morning the bout ends.

On this week the two sums differ by 16 minutes: sixteen separate empty minutes inside bouts. The day bars differ by much more, because each night is assigned to the morning it ends. The red dashed mark sits at the corrected height across the naive bar, so a miss is visible on the bar that used the calendar date.

::

	python docs/example/calc_durations.py

.. image:: example/sleep_durations.png
   :alt: Naive and corrected sleep duration for the example week, with a red mark at the corrected height
   :width: 100%


Reproducing the figures
-----------------------

From a clone of the repository, with ``mhealthdata`` installed and Matplotlib available for the plots:

::

	bash docs/example/reproduce.sh

That writes ``intervals.csv``, ``weekly_plot.png``, ``daily_plot.png``, and ``sleep_durations.png`` into ``docs/example/``.
