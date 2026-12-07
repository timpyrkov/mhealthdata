
Loading data
------------

.. autofunction:: mhealthdata.parsers.get_sleep_dict

.. autofunction:: mhealthdata.parsers.get_tz_src_dict

Fitbit
------

.. autoclass:: mhealthdata.parsers.FitbitLoader
   :members:
   :inherited-members:

Apple Health
------------

.. autoclass:: mhealthdata.parsers.HealthkitLoader
   :members:
   :inherited-members:

Samsung Health
--------------

.. autoclass:: mhealthdata.parsers.ShealthLoader
   :members:
   :inherited-members:

Google Health
-------------

.. autoclass:: mhealthdata.parsers.GoogleHealthLoader
   :members:
   :inherited-members:

Time zones
----------

.. automodule:: mhealthdata.tz
   :members: localize, TZ_SRC

.. automodule:: mhealthdata.tz_fix
   :members: tz_fix, tz_fix_steps_vs_bpm, tz_fix_steps_vs_sleep, tz_fix_sleep_vs_bpm

Plotting
--------

.. automodule:: mhealthdata.utils
   :members: find_intervals, xticks_hours, xticks_dates
