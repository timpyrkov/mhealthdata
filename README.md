[![Python Versions](https://img.shields.io/pypi/pyversions/mhealthdata?style=plastic)](https://pypi.org/project/mhealthdata/)
[![PyPI](https://img.shields.io/pypi/v/mhealthdata?style=plastic)](https://pypi.org/project/mhealthdata/)
[![License](https://img.shields.io/pypi/l/mhealthdata?style=plastic)](https://opensource.org/licenses/MIT)
[![Documentation Status](https://readthedocs.org/projects/mhealthdata/badge/?version=latest)](https://mhealthdata.readthedocs.io/en/latest/?badge=latest)

# mHealthData
## Wearable health data to NumPy

# Features
- Reads the data exports of `Apple Health`, `Samsung Health` and `Fitbit` **straight from the zip** — no unzipping
- Streams the XML, so a 2.4 GB Apple Health export fits in under 1 GB of RAM
- Resamples to per-minute and per-day numpy arrays on one week-aligned day grid:
    - (N days × 1440 minutes) for `steps`, `sleep` and `bpm`
    - (N days) for `weight`, `rhr` and `hrv`
- Device-centric: arrays for all devices, for phones, for wearables, for apps, and for each device
- Honest about time zones: every track says whether it is on `UTC` or `Local` time, a daily `tz` track
  says what the offset was and where that came from, and `localize` puts everything on local time
- Workouts (`workouts.csv`) and per-day country/city (`locations.csv`), never raw coordinates

# Installation
```
pip install mhealthdata
```
Optional, for GPS → time zone and GPS → country/city of workout routes (offline lookups):
```
pip install "mhealthdata[geo]"
```
The deprecated 0.1 loaders in `mhealthdata.legacy` also need `pip install "mhealthdata[legacy]"` (matplotlib, pytz).

# Quick start

## Command line
```
python -m mhealthdata healthkit ~/Downloads/export.zip ~/out
python -m mhealthdata samsung   ~/Downloads/samsunghealth_user_20240720120000.zip ~/out
python -m mhealthdata fitbit    ~/Downloads/MyFitbitData.zip ~/out -l
```
(`mhealthdata healthkit …` works too once the package is installed.)
- `-l / --localize` puts every track on local time (see [Time zones](#time-zones))
- `--tz-file F` adds a time-zone file for days the export says nothing about; `--tz-file-override` lets it win over the export
- `--device-map F` (Apple Health) assigns data sources to `mobile` / `wearable` / `mobapp` / `skip` by hand
- If the input is a folder of user folders (`Alice/export.zip`, `Bob/export.zip`, …), each user is written to `OUT/<user>/`

Output folder:

| File | Contents |
|---|---|
| `all.npz` | every source combined |
| `mobile.npz`, `wearable.npz`, `mobapp.npz` | phones / watches, bands, rings, scales / third-party apps |
| `<Device>.npz` | one device, e.g. `iPhone.npz`, `Apple_Watch.npz`, `Oura.npz` |
| `userdata.json` | date of birth, sex, height, and the list of data sources with their class |
| `weight.csv` | full weight history |
| `workouts.csv` | one row per workout: UTC and local times, type, duration, distance, calories, heart rate, country/city |
| `locations.csv` | one row per day: time-zone offset, its source, country/city |
| `run.json` | what was read, how long it took, warnings |

## Python
```python
import mhealthdata

wd = mhealthdata.load("~/Downloads/export.zip")    # or HealthkitLoader / ShealthLoader / FitbitLoader
print(wd.devices)        # ['all', 'mobile', 'wearable', 'mobapp', 'iPhone', 'Apple_Watch', ...]
print(wd.clocks)         # {'steps': 'UTC', 'sleep': 'UTC', 'bpm': 'UTC'}

data = wd.get_device_data("wearable", localize=True)
wd.save("~/out")         # same files as the command line
```
The export is parsed once, when the loader is created; arrays are built on request.

## The arrays
```python
import numpy as np
from datetime import date

data = np.load("out/all.npz")
dates = [date.fromordinal(d) for d in data["idate"]]   # ordinal days (January 1st of year 1 is day 1)
print(f"Date range {dates[0]} - {dates[-1]}")
```

| Key | Shape, type | Meaning |
|---|---|---|
| `idate` | (N,) int | ordinal day; the grid is padded to whole weeks, Monday to Sunday |
| `steps` | (N, 1440) uint8 | steps per minute |
| `bpm` | (N, 1440) uint8 | heart rate, beats per minute |
| `sleep` | (N, 1440) uint8 | sleep stage: 0 no sleep, 1 awake, 2 in bed / no stage, 3 REM, 4 restless, 5 light, 6 asleep, 7 deep |
| `weight`, `rhr`, `hrv` | (N,) uint8 | weight in kg, resting heart rate, HRV (SDNN in ms, Apple Health only) — daily median |
| `steps_clock`, `sleep_clock`, `bpm_clock` | str | `"UTC"` or `"Local"`: the clock of each minute track |
| `tz` | (N,) float32 | local − UTC offset in minutes for each day; NaN = unknown |
| `tz_src` | (N,) uint8 | where `tz` came from: 0 none, 1 record, 2 tag, 3 GPS, 4 export, 5 aligned, 6 file, 7 guessed |
| `platform`, `device`, `dob`, `sex`, `height_cm` | scalars | |

- **Zero means no data** (and also "not walking" / "not sleeping" for `steps` and `sleep`).
- Values are clipped to 0–255. Where sources overlap, `steps` takes the larger count, `bpm` the mean,
  and `sleep` the most detailed stage.

Plot one day:
```python
import matplotlib.pyplot as plt

i = 9    # day 10
plt.title(f"Date {dates[i]}")
for k in ["steps", "sleep", "bpm"]:
    plt.plot(data[k][i], label=f'{k} ({data[k + "_clock"]})')
plt.legend()
plt.show()
```

## Time zones
Every platform stores time differently:

| Platform | `steps` | `sleep` | `bpm` | Where the daily `tz` comes from |
|---|---|---|---|---|
| Apple Health | UTC | UTC | UTC | time-zone tags on records, workout GPS routes, the export's own offset |
| Samsung Health | Local | UTC | UTC | the offset stamped on every record |
| Fitbit | UTC | Local | UTC | aligning each night's (local) sleep with its (UTC) steps and heart rate |

By default the arrays keep the clock the platform used, and `tz` is NaN on days with no evidence.
With `-l` / `localize=True` every track is moved to local time: unknown days take the offset of the
nearest day with evidence and are flagged `tz_src = 7` (guessed). A time-zone file (`--tz-file`) fills
those days with what you know instead.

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
- `HealthkitLoader`, `ShealthLoader` and `FitbitLoader` keep their names but now use the streaming readers.
  They accept a zip directly, have no pandas `df` attribute, and name devices by group
  (`all`, `mobile`, `wearable`, `mobapp`) and by device instead of by raw source name.
- Arrays are no longer converted to local time silently: check `<track>_clock`, or pass `localize=True`.
- `tz` is now float32 minutes with NaN for unknown days, plus the new `tz_src`.
- The 0.1 pandas loaders are still available as `mhealthdata.legacy.HealthkitLoader` etc. (deprecated).

# Documentation

[https://mhealthdata.readthedocs.io](https://mhealthdata.readthedocs.io)
