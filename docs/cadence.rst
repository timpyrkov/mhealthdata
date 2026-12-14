Walking and running cadence
===========================

``scripts/find_my_cadence.py`` finds a person's typical **walking** and **running cadence** (steps/min) from minute-level step counts. It builds a histogram of how many minutes were spent at each step rate and looks for peaks: a walking peak, and a running peak at a higher rate.

``find_my_cadence.py`` is a single standalone script (NumPy, SciPy, pandas; Matplotlib only for ``--show``). It can be used both as a command-line tool and as a Python module. The file is in `scripts/ <https://github.com/timpyrkov/mhealthdata/tree/master/scripts>`_ on GitHub.


Input
-----

- **Step counts only.** The array must be integer minute step counts within **0–255** steps/min. Any other array is rejected with a warning: float arrays, negative values, or values above 255. Activity counts and MIMS are not supported, because their walking peak does not behave like a cadence (see :ref:`cadence-validation`).
- **Single-person npz** (dailynpz format): a ``steps`` array of shape ``(days, 1440)``. The UID is the file name without ``.npz``.
- **Multi-person npz** (NHANES format): one row per person, ``userid`` (UIDs) and the step array, for example ``steps`` or ``scsslsteps``. If a ``status`` array is present, minutes with status Missing (0) or Non-wear (3) are excluded. The file is handled like a folder: one CSV row per person.
- **Folder**: all ``*.npz`` files in it, one person per file, read in parallel.


Algorithm
---------

All days of a person are pooled into one histogram. ``N[k]`` is the number of minutes with exactly ``k`` steps, ``k = 0..255``. The analysis works on ``y = log(N + 1)``.

1. **Walking pass**

   - **Smooth** ``y`` with a box window of 5 bins.
   - **Detrend.** Fit a straight line to ``y`` over 10–200 steps/min and subtract it. This removes the falling background of low-activity minutes so that the walking bump becomes a peak.

     - Bins below 10 steps/min are excluded and act as an edge.
     - Negative values after detrending are kept as they are. Peaks are judged by prominence, so the zero level does not matter.

   - **Find true peaks.** A peak needs lower values on both sides, so an edge bin is never a peak. A flat-topped peak (a plateau) is placed at its center (``scipy.signal.find_peaks``).
   - **Noise safeguard.** Each peak's prominence is divided by the expected Poisson counting noise at that bin, ``sigma = sqrt(conv(1/(N+1), kernel^2))``. This makes one threshold work for persons with a few days or with years of data.
   - **Walking cadence** = the most prominent peak in **80–140** steps/min (110 ± 30) that is at least **5 sigma**. If there is none, walking is "not found" and running is not searched.

2. **Running pass**

   - Light smoothing (box window of 3 bins), no detrending.
   - **Running cadence** = the most prominent peak of at least **6 sigma** within **1.2–1.8 × walking cadence**, so running is always strictly faster than walking.

3. **NHANES settings** (``-n ARRAY``)

   - Walking only.
   - Hann window of 31 bins, exponential background fitted over 80–250 steps/min, at least **4 sigma**, in the same 80–140 window.
   - Running is not searched: in NHANES it was not detectable above chance with any settings.

4. **Bucketed data** (detected automatically for each person, see :ref:`cadence-bucketed`): the histogram is counted in buckets instead of minutes, and settings tuned for buckets are used.

5. **Optional running imputation** (``--impute-run``): if walking is known but running is not, running is set to ``round(1.4 × walking)`` and marked ``RunImputed = 1``.

6. **Optional walking imputation** (``--impute-walk``): if no walking peak is found, walking is set to the adult average and marked ``WalkImputed = 1`` (see :ref:`cadence-impute-walk`). This option also turns on running imputation, so running is then imputed from the imputed walking cadence.

All cadences are integers (1 steps/min histogram bins).


.. _cadence-bucketed:

Bucketed data (e.g. Samsung Health)
-----------------------------------

Some sources only store step totals per 10, 15, 30 or 60 minutes. Samsung Health, for example, uses 10-minute buckets, which are spread evenly over the minutes of the bucket.

**Detection.** A person is treated as bucketed with bucket length ``b`` if at least 90% of their active day-aligned ``b``-minute blocks (on average at least 2 steps/min) are evenly spread (max − min ≤ 1 step). Sizes are tried from the largest: 60, 30, 15, 10.

- No minute-level person in the Apple Watch, iPhone, Fitbit-1 or NHANES hip data reaches this threshold: at most 5%, 27% and 2% of blocks look evenly spread there.
- Some persons in the other datasets are flagged as bucketed: 13 in Fitbit-2, 93 in Stanford COVID-19 (mostly 15-minute buckets) and 2 in NHANES hip.

**Why it matters.** A bucket shows up as ``b`` identical minutes. Treating them as ``b`` separate minutes makes the noise look √b times smaller than it really is. In a simulation, minute data from Fitbit-2, iPhone and Apple Watch (1000 persons each) was re-bucketed the Samsung way. With the minute settings, 78–91% of fake bump-free histograms then showed a "walking peak" and 53–62% a "running peak".

**Correction.** The histogram is divided by ``b``, so it counts buckets. Settings re-tuned on the simulation are used:

- **walking:** Hann window of 13 bins, linear fit over 10–200, at least 4 sigma;
- **running:** Hann window of 13 bins, no detrending, at least 3 sigma.

False hits on fake data are then about 2–3% for walking and 0.3% for running.

**Limitation.** Bucket averages mix walking with pauses, so cadence comes out lower than from minute data:

- walking by a median of 4 (Fitbit-2) to 11 (iPhone) steps/min;
- running by 1–3 steps/min.

Detection rates are also lower:

.. list-table::
   :header-rows: 1

   * -
     - Minute data
     - 10-min buckets
   * - Walking found
     - 92–97%
     - 38–61%
   * - Running found
     - 35–43%
     - 5–12%

Of the running peaks found in bucketed data, 97–98% also had a running peak in minute data.

Because the offset depends on the device, it is not corrected. Bucketed persons are flagged with a note (screen and plot) and a ``Bucket`` column in the CSV (bucket length in minutes).


.. _cadence-validation:

Validation
----------

The parameters were chosen by gridsearch on about 62,000 persons in 13 dataset variants: Fitbit ×2, Stanford COVID-19 (Fitbit), Apple Watch, iPhone, NHANES hip steps 2005–06, and NHANES wrist steps 2011–14 from 7 step algorithms (the same persons). The search used random subsamples of 2000 persons per variant.

- **Scoring against fake data.** Each config was scored by its detection rate on real histograms minus its rate on fake histograms. A fake histogram is Poisson-resampled from a decreasing convex fit of the person's own histogram: same counts, no bumps.
- **False hits** on the fake histograms:

  - walking about 3–4% with the default settings (1–6% for most NHANES step algorithms with the NHANES settings, 12% for scrf);
  - running about 0.2–0.4%.

- **Even/odd-day agreement.** Splitting each person's days into two halves gives the same cadence within ±5 (walking) or ±8 (running) steps/min much more often than for halves paired between random persons.

Detection rates with the current settings (persons with any steps):

.. list-table::
   :header-rows: 1

   * - Dataset
     - Persons
     - Walking found
     - Walking + running
     - Median walking
     - Median running
   * - iPhone
     - 15305
     - 96%
     - 41%
     - 109
     - 159
   * - Apple Watch
     - 5672
     - 91%
     - 36%
     - 110
     - 162
   * - Fitbit-1
     - 2935
     - 96%
     - 31%
     - 113
     - 160
   * - Fitbit-2
     - 5108
     - 96%
     - 36%
     - 113
     - 163
   * - Stanford COVID-19
     - 2162
     - 76%
     - 17%
     - 107
     - 160
   * - NHANES hip steps (``-n steps``)
     - 7430
     - 33%
     - –
     - 107
     - –
   * - NHANES wrist scssl (``-n scsslsteps``)
     - 14659
     - 64%
     - –
     - 102
     - –
   * - NHANES wrist scrf / oak / vsrev
     - ~14650
     - 71% / 31% / 25%
     - –
     - 100–105
     - –
   * - NHANES wrist vs / acti / adept
     - ~14650
     - 15% / 7% / 3%
     - –
     - 100–102
     - –

**Sanity checks against demographics:**

- **Height.** Walking cadence falls with height: about −1 to −3 steps/min per 10 cm, adjusted for sex and age, in NHANES and Fitbit.
- **Sex.** Women walk with a higher cadence than men: by 1–5 steps/min, effect size 0.1–0.8 SD.
- **Counts and MIMS fail these checks.** The walking peak from hip ActiGraph counts goes *up* with height, and the one from wrist MIMS shows no relation. That is why only step counts are accepted.

**Limitations:**

- **Running needs a walking peak.** Running is only searched relative to the detected walking cadence. Under the default settings, the running window is within 1.2–1.8 × walking.
- **Low-cadence windows.** Walking at 80 steps/min would put the running window at 96–144.
- **Fixed walking window.** A cadence outside 80–140 steps/min cannot be reported.


.. _cadence-impute-walk:

Imputed walking cadence
-----------------------

Walking cadence is the step rate of a continuous, dedicated walk. A person who walks little still has one; their histogram just rarely reaches it, which shows how little they walk. So when no walking peak is found, ``--impute-walk`` does not read a value off the person's own histogram. It uses the average of adults with a detected peak, from what is known about the person:

.. list-table::
   :header-rows: 1
   :widths: 30 45 12 13

   * - Known
     - Imputed walking cadence (steps/min)
     - Residual SD
     - Within 10
   * - sex and height
     - sex average − 0.272 × (height − 164.5 cm for women, 178.1 cm for men)
     - 7.40
     - 85%
   * - sex only
     - female 114.7, male 110.3
     - 7.65
     - 83%
   * - sex unknown (height is then not used)
     - 112.5 (population average, both sexes weighted equally)
     - 7.95
     - 81%

- **Running:** ``--impute-walk`` also turns on ``--impute-run``, so an imputed walking cadence gets running = round(1.4 × walking) as well. ``WalkImputed`` and ``RunImputed`` mark each imputed value.
- **Source:** 4,590 Fitbit users aged 20 and over with a detected walking peak. The residual SD and the share within 10 steps/min describe how far a person's real cadence typically lies from the imputed value.
- **Sex and height:** women walk about 4 steps/min faster than men; within each sex, cadence falls by about 2.7 steps/min per 10 cm of height. The same pattern (women 2–6 steps/min faster, 1–3 steps/min less per 10 cm) holds in NHANES on the hip and on seven wrist step algorithms. Age is not used: adult cadence is flat with age on every device.
- **Device level:** the averages are for Fitbit. NHANES step counts sit lower (hip about 107, wrist algorithms 100–105 steps/min), so imputed values on other devices may be a few steps/min high. NHANES devices also show a weaker height effect (about 1.0–1.5 steps/min per 10 cm, against 2.7 for Fitbit); the difference stays well inside the residual SD.
- **Where sex and height come from:** the npz metadata (``sex``, ``height_cm``, written by the mhealthdata parsers), ``--sex`` / ``--height`` for a single file, or ``--userdata`` with a csv of ``UID`` plus ``sex`` (or ``gender``: male / female / m / f) and ``height`` columns. Heights outside 120–230 cm are ignored.
- **Not used:** the shape of the histogram. Its log-log slopes explain at most 7% of the variance in detected walking cadence.


Command line
------------

::

	python scripts/find_my_cadence.py -i INPUT [-n ARRAY] [-s [PNG]] [-o CSV] [--impute-run]
	                                  [--impute-walk] [--sex {male,female}] [--height CM] [--userdata CSV] [-j JOBS]

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Option
     - Meaning
   * - ``-i, --input``
     - npz file (single- or multi-person) or a folder with npz files
   * - ``-n, --nhanes ARRAY``
     - use NHANES settings (walking only) on this step array, e.g. ``steps``, ``scsslsteps``. Without ``-n``: common settings on ``steps``
   * - ``-s, --show [PNG]``
     - single-person file only: plot to PNG (default ``cadence.png``)
   * - ``-o, --output CSV``
     - multiple persons only: output CSV (default ``cadence.csv``, must end in ``.csv``)
   * - ``--impute-run``
     - impute a missing running cadence as round(1.4 × walking); adds columns ``WalkImputed`` and ``RunImputed``
   * - ``--impute-walk``
     - impute a missing walking cadence as the adult average for the given sex (and height), see :ref:`cadence-impute-walk`; also turns on ``--impute-run``
   * - ``--sex``, ``--height CM``
     - single-person file only: sex and height for ``--impute-walk`` (default: npz metadata, if any)
   * - ``--userdata CSV``
     - csv with ``UID`` and optional ``sex`` / ``gender`` and ``height`` columns, for ``--impute-walk``
   * - ``-j, --jobs``
     - parallel readers for folders (default 8)

**1. Single-person file with a plot**

::

	$ python scripts/find_my_cadence.py -i FBBT-0000-0016.npz -s
	UID: FBBT-0000-0016
	Walking: 112 steps/min
	Running: 143 steps/min
	Plot saved to cadence.png

- **Output:** printed only; no CSV is written.
- **The plot:** the raw log(N + 1) histogram (bin 0, minutes without steps, is left empty), with a red star above the walking bin and a blue star above the running bin. An imputed run gets a hollow star.
- **Problems are stated in words.** For example: "Walking cadence not found: no significant peak at 80-140 steps/min", "Running peak not found", or "running cadence imputed as 1.4 x walking cadence". They appear on screen and as a red caption under the plot.

**Single-person file with imputation**

::

	$ python scripts/find_my_cadence.py -i FBBT-0000-0469.npz --impute-walk --sex female --height 165
	UID: FBBT-0000-0469
	Walking: 115 steps/min (imputed: no walking peak)
	Running: 161 steps/min (imputed as 1.4 x walking)
	Note: walking cadence imputed from the female average, corrected for height 165 cm.

Imputed cadences are drawn as hollow stars in the plot.

**2. Multi-person file (NHANES) to CSV**

::

	$ python scripts/find_my_cadence.py -i nhanes_wrist_steps_full.npz -n scsslsteps -o nhanes_scssl.csv
	19931 persons: walking detected 46.9%; running detected 0.0%. Saved to nhanes_scssl.csv

::

	UID,Walking,Running
	62161,102,
	62162,,

**3. Folder of single-person files to CSV**

::

	$ python scripts/find_my_cadence.py -i /path/to/dailynpz -o cadence.csv --impute-walk
	2240 persons: walking detected 73.5%, imputed 593; running detected 16.2%, imputed 1877. Saved to cadence.csv
	Note: 93 persons with bucketed steps (column Bucket, minutes); their cadence comes from bucket averages, typically 4-13 steps/min below minute-level.

::

	UID,Walking,Running,WalkImputed,RunImputed,Bucket
	A06L7KF,112,157,1,1,1
	A0822M0,103,144,0,1,1

**CSV columns:**

- ``UID``, ``Walking``, ``Running``: integers in steps/min, empty if not found.
- ``WalkImputed``, ``RunImputed`` (only with ``--impute-walk`` or ``--impute-run``): 1 = imputed, 0 = detected, empty = no value (e.g. no walking cadence with ``--impute-run`` alone, so nothing to scale running from).
- ``Bucket`` (only if any person has bucketed steps): bucket length in minutes, 1 = minute-level.

**Bucketed single-person file (Samsung Health)**

::

	$ python scripts/find_my_cadence.py -i Samsung_Tim/All.npz -s
	UID: All
	Walking: 101 steps/min
	Running: 147 steps/min
	Note: Steps in 10-min buckets: cadence from bucket averages, typically 4-13 steps/min below minute-level cadence.
	Plot saved to cadence.png


Python API
----------

Run Python from the ``scripts/`` folder (or put it on ``sys.path``) to import the script as a module::

	import numpy as np
	from find_my_cadence import find_my_cadence, find_cadences, steps_histogram, rowwise_histogram

	steps = np.load("FBBT-0000-0016.npz")["steps"]          # (days, 1440), integers 0-255
	find_my_cadence(steps)                                    # {'Walking': 112, 'Running': 143, 'Bucket': 1}
	find_my_cadence(steps, impute_run=True)                   # adds 'WalkImputed', 'RunImputed': 0, 1 or None
	find_my_cadence(steps, impute_walk=True, sex="female", height=165)   # walking and running imputed if missing
	walk_reference("male", 180)                               # imputed walking cadence: 109.8

	d = np.load("nhanes_wrist_steps_full.npz")                # one row per person
	mask = ~np.isin(d["status"], (0, 3))
	df = find_cadences(rowwise_histogram(d["scsslsteps"], mask), nhanes=True)  # Walking, Running columns

- ``cadences(hist, nhanes=False, bucket=1)`` returns the raw ``(N, 2)`` float array (NaN = not found) for ``(N, 256)`` histograms.
- ``bucket_size(steps)`` detects the bucket length of one person (1 = minute data). Pass it as ``bucket=`` to ``cadences`` / ``find_cadences``; ``find_my_cadence`` does this automatically.
- ``is_step_counts(x)`` checks the input rule (integers within 0–255).
