[![Python Versions](https://img.shields.io/pypi/pyversions/mhealthdata?style=plastic)](https://pypi.org/project/mhealthdata/)
[![PyPI](https://img.shields.io/pypi/v/mhealthdata?style=plastic)](https://pypi.org/project/mhealthdata/)
[![License](https://img.shields.io/pypi/l/mhealthdata?style=plastic)](https://opensource.org/licenses/MIT)
[![Documentation Status](https://readthedocs.org/projects/mhealthdata/badge/?version=latest)](https://mhealthdata.readthedocs.io/en/latest/?badge=latest)

# mHealthData
## Wearable health data to NumPy

# Features
- Reads the data exports of `Apple Health`, `Samsung Health`, `Fitbit` and `Google Health` **straight from the zip** — no unzipping
- Streams the XML, so a 2.4 GB Apple Health export fits in under 1 GB of RAM
- Resamples to per-minute and per-day numpy arrays on one week-aligned day grid:
    - (N days × 1440 minutes) for `steps`, `sleep` and `bpm`
    - (N days) for `weight`, `rhr` and `hrv`
- Device-centric: arrays for all devices, for phones, for wearables, for apps, and for each device
- Honest about time zones: every track says whether it is on `UTC` or `Local` time, a daily `tz` track
  says what the offset was and where that came from, and `localize` puts everything on local time
- Workouts and a daily zone name (`Europe/Madrid`) inside the npz, never raw coordinates

# Installation
```
pip install mhealthdata
```
Optional, for GPS → time zone and GPS → country/city of workout routes (offline lookups):
```
pip install "mhealthdata[geo]"
```

# Quick start

## Command line
```
python -m mhealthdata healthkit ~/Downloads/export.zip ~/out
python -m mhealthdata samsung   ~/Downloads/samsunghealth_user_20240720120000.zip ~/out
python -m mhealthdata fitbit    ~/Downloads/MyFitbitData.zip ~/out -l
python -m mhealthdata googlehealth ~/Downloads/takeout.zip ~/out -l
```
(`mhealthdata healthkit …` works too once the package is installed.)
- `-l / --localize` puts every track on local time (see [Time zones](#time-zones))
- `-u / --usetzfromfile F` reads a time-zone file and uses it for every day the file covers
- If the input is a folder of user folders (`Alice/export.zip`, `Bob/export.zip`, …), each user is written to `OUT/<user>/`

Output folder:

| File | Contents |
|---|---|
| `All.npz` | every source combined |
| `Mobile.npz`, `Wearable.npz`, `Mobapp.npz` | phones / watches, bands, rings, scales / third-party apps |
| `<Device>.npz` | one device, e.g. `iPhone.npz`, `Apple_Watch.npz`, `Oura.npz` |

The folder contains only these `.npz` files. Date of birth, sex, and height are inside each file's `metadata`.

## Python
```python
import mhealthdata

wd = mhealthdata.HealthkitLoader("~/Downloads/export.zip")    # or ShealthLoader / FitbitLoader / GoogleHealthLoader
print(wd.devices)        # ['All', 'Mobile', 'Wearable', 'Mobapp', 'iPhone', 'Apple_Watch', ...]
print(wd.clocks)         # {'steps': 'UTC', 'sleep': 'UTC', 'bpm': 'UTC'}

data = wd.get_device_data("Wearable", localize=True)
wd.save("~/out")         # same files as the command line
```
The export is parsed once, when the loader is created; arrays are built on request.

## The arrays
```python
import numpy as np
from datetime import date

data = np.load("out/All.npz")
dates = [date.fromordinal(d) for d in data["idate"]]   # ordinal days (January 1st of year 1 is day 1)
print(f"Date range {dates[0]} - {dates[-1]}")
```

| Key | Shape, type | Meaning |
|---|---|---|
| `idate` | (N,) int | ordinal day; the grid is padded to whole weeks, Monday to Sunday |
| `steps` | (N, 1440) uint8 | steps per minute |
| `bpm` | (N, 1440) uint8 | heart rate, beats per minute |
| `sleep` | (N, 1440) uint8 | sleep stage: 0 no sleep, 1 awake, 2 in bed / no stage, 3 REM, 4 restless, 5 light, 6 asleep, 7 deep |
| `rhr`, `hrv`, `weight` | (N,) uint8 | resting heart rate, HRV (SDNN in ms, Apple Health only), weight in kg — daily median. Omitted when the device has none |
| `workout` | (N,) int16 | minute past midnight when a non-walk workout starts; -1 on other days. `Walk` and `Walking` are ignored. Omitted when the device has none |
| `location` | (N,) str | zone name such as `Europe/Madrid`; `""` on days with none. Omitted when every day is blank |
| `tz` | (N,) int16 | local − UTC offset in minutes for each day; -1 = unknown. Omitted when every day is unknown |
| `tz_src` | (N,) uint8 | where `tz` came from: 0 none, 1 record, 2 tag, 3 GPS, 4 export, 5 aligned, 6 file, 7 guessed |
| `metadata` | str | JSON. Always has `platform` and `device`. Clock labels are included only for the minute tracks in the file. `dob`, `sex`, and `height_cm` are present only when the export has them |

- **Zero means no data** (and also "not walking" / "not sleeping" for `steps` and `sleep`).
- Values are clipped to 0–255. Where sources overlap, `steps` takes the larger count, `bpm` the mean,
  and `sleep` the most detailed stage.

Plot one day:
```python
import json
import matplotlib.pyplot as plt

meta = json.loads(str(data["metadata"]))
i = 9    # day 10
plt.title(f"Date {dates[i]}")
for k in ["steps", "sleep", "bpm"]:
    plt.plot(data[k][i], label=f'{k} ({meta[k + "_clock"]})')
plt.legend()
plt.show()
```

## Time zones
Every platform stores time differently:

| Platform | `steps` | `sleep` | `bpm` | Where the daily `tz` comes from |
|---|---|---|---|---|
| Apple Health | UTC | UTC | UTC | time-zone tags on records, workout GPS routes, the export's own offset |
| Samsung Health | Local | UTC | UTC | the offset stamped on records; days still empty are filled from steps, sleep, and heart rate |
| Fitbit | UTC | Local | UTC | each night's local sleep lined up with UTC steps and heart rate; the same search fills days that alignment left blank |
| Google Health | UTC | UTC | UTC | offset stamped on sleep stages and exercises, then workout GPS |

Older Google Health sleep sessions stamped `+00:00` keep a local clock face. Those times are shifted with a nearby stamped offset and then stored as UTC, like the stage rows.

By default the arrays keep the clock the platform used, and `tz` is -1 on days with no evidence.
With `-l` / `localize=True` every track is moved to local time: unknown days take the offset of the
nearest day with evidence and are flagged `tz_src = 7` (guessed). `-u` / `--usetzfromfile` reads a
time-zone file and uses its offset on every day the file covers.

## Data correlations
```python
from scipy.stats import pearsonr

x, y = data["rhr"], data["weight"]
mask = (x > 0) & (y > 0)     # IMPORTANT: zero values are missing data
r, p = pearsonr(x[mask], y[mask])
print(f"Correlation {r:.2f}, P-value {p:.2g}")
```
- Missing data are a real problem in wearable data analysis.
- A study [Pyrkov T.V. et al., Nat Comms 12, 2765 (2021)](https://www.nature.com/articles/s41467-021-23014-1) shows high consistency of recovery rates in quite different biological signals - physical activity measured by consumer wearable devices and laboratory blood cell counts. The typical recovery time is 1-2 weeks. The finding suggests it may be safe to use averaging windows or impute data gaps of several days (though both affect noise and correlation and therefore should be used with caution).

# Upgrading from 0.1
- `HealthkitLoader`, `ShealthLoader` and `FitbitLoader` keep their names. `GoogleHealthLoader` is new.
  Pass the export zip (or a folder that holds it). There is no `load()`, no `.df`, and no `dataframes`.
- Device names are `All`, `Mobile`, `Wearable`, `Mobapp`, then one name per device. The old lowercase `all` / `wearable` keys are gone.
- Arrays stay on the export's own clock unless you pass `-l` or `localize=True`. `tz` is int16 minutes, local minus UTC, and -1 on an unknown day. `tz_src` says where that value came from.
- `mhealthdata[legacy]` is no longer an install extra.

# Documentation

[https://mhealthdata.readthedocs.io](https://mhealthdata.readthedocs.io)
