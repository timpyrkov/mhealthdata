Scripts
=======

A clone of the repository includes one command-line script per job: read one export, plot one npz, or shift one npz onto local time. The files are in `scripts/ <https://github.com/timpyrkov/mhealthdata/tree/master/scripts>`_ on GitHub. Run them from that clone, with ``mhealthdata`` installed in the same Python. Each script prints an example and its defaults with ``-h``.


Reading an export
-----------------

::

	python scripts/parse_my_fitbit.py -i MyFitbitData.zip -o out
	python scripts/parse_my_healthkit.py -i export.zip -o out
	python scripts/parse_my_samsunghealth.py -i samsunghealth.zip -o out
	python scripts/parse_my_googlehealth.py -i takeout.zip -o out

``-i`` is the export zip, or a folder that holds one. For Google Health it is a Takeout zip. ``-o`` is the folder for the npz files. The folder holds the same files as ``python -m mhealthdata``: ``All.npz``, ``Mobile.npz``, ``Wearable.npz``, ``Mobapp.npz``, and one npz per device.

- ``-l`` puts every track on local time. Days still unknown take the nearest observed offset. Default: off.
- ``-u`` reads a time-zone file (``motionscope_locations_v1`` JSON) and uses its offset on every day the file covers. Default: none.
- ``-q`` hides the progress bar. Apple Health and Google Health draw one. Default: off.


Plotting
--------

``show_my_data.py`` needs Matplotlib (``pip install matplotlib``).

::

	python scripts/show_my_data.py -i Wearable.npz
	python scripts/show_my_data.py -i Wearable.npz -w -s -o plots

With no ``-w``, it writes ``<stem>.png`` in the current directory: four panels for the whole date range (daily steps, sleep hours, mean heart rate, and the time-zone offset). ``-o`` is the folder for the png files. Default: the current directory.

- ``-w`` writes one landscape png per 18 weeks. Each week draws steps, heart rate, and sleep on the same axes. The file name is ``<stem>_<monday>.png``. Default: off.
- ``-s`` draws sleep as stages on the weekly figure. On the whole-range figure, awake minutes stay out of the sleep-duration panel. Default: off, so sleep is one band and awake counts toward duration.

Colours are fixed in the script: steps dark green, sleep violet, heart rate light red, time zone orange. Sleep stages run from purple (deep) to blue (awake).


Local time
----------

::

	python scripts/localize_my_data.py -i Wearable.npz
	python scripts/localize_my_data.py -i Wearable.npz -o Wearable_local.npz -u locations.json

This writes a copy of one npz with steps, sleep, and bpm on local time. Other arrays are copied as they are. With no ``-o``, the copy is the input name with ``_loc`` before the extension, so ``Wearable.npz`` becomes ``Wearable_loc.npz`` in the same folder.

Tracks already marked Local stay where they are. UTC tracks are shifted by the daily ``tz`` in the file. Days still unknown take the nearest observed offset. ``-u`` replaces that offset on every day the file covers. Default: none.
