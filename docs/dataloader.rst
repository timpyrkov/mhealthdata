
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

.. autoclass:: mhealthdata.parsers.AppleHealthLoader
   :members:
   :inherited-members:

Samsung Health
--------------

.. autoclass:: mhealthdata.parsers.SamsungHealthLoader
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

.. automodule:: mhealthdata.align
   :members: align_clock, align_file, resolve_clocks, drift_shift, PLATFORM_CLOCKS

.. automodule:: mhealthdata.tz_fix
   :members: tz_fix, tz_fix_steps_vs_bpm, tz_fix_steps_vs_sleep, tz_fix_sleep_vs_bpm, detect_clocks, steps_bpm_aligned, steps_sleep_aligned, day_costs, sleep_episodes, episode_penalties, episode_costs

Intervals
---------

.. automodule:: mhealthdata.utils
   :members: find_intervals, fill_gaps, clean_bpm
