# -*- coding: utf-8 -*-
"""
Shared part of the dataset loaders: zip or folder access, csv cleaning, records -> week-padded
npz, and the batch run.

A dataset reader only has to say which samples exist and return, for one sample, records per
track (``t0``, ``t1`` seconds on the dataset clock, ``value``) plus a platform and a device.
Everything else (grid, dtype, metadata, output layout) is done here, the same way for every dataset.
"""

import io
import os
import csv
import json
import time
import datetime as dt
import shutil
import zipfile
from collections import Counter

import numpy as np
import pandas as pd

from mhealthdata import grid, export

TRACKS = ("steps", "sleep", "bpm")
DAILY = ("rhr", "hrv", "weight")     # one value per day (median of the day's records)
NPZ_DIR = "dailynpz"
USERDATA = "userdata.csv"
LOGFILE = "parse_log.md"
# Non-bulk files copied unchanged to the output folder
DOC_EXT = {".csv", ".tsv", ".txt", ".md", ".json", ".xlsx", ".xls", ".pdf"}
UNKNOWN = "N/A"


def tilde(path):
    """Path with the home folder written as ``~`` (no user name in logs)."""
    path = os.path.abspath(os.path.expanduser(str(path)))
    home = os.path.expanduser("~")
    return "~" + path[len(home):] if path == home or path.startswith(home + os.sep) else path


def _junk(name):
    """macOS metadata and folder entries."""
    base = name.rsplit("/", 1)[-1]
    return not base or "__MACOSX" in name or base.startswith("._") or base == ".DS_Store"


class Source:
    """
    Read-only access to the members of a zip or a folder.

    Parameters
    ----------
    path : str
        Zip file or folder.
    """

    def __init__(self, path):
        """Open the zip, or list the folder recursively."""
        self.path = os.path.expanduser(str(path))
        self.is_zip = os.path.isfile(self.path)
        if self.is_zip:
            self.zf = zipfile.ZipFile(self.path)
            self.names = [i.filename for i in self.zf.infolist() if not i.is_dir() and not _junk(i.filename)]
        else:
            self.zf = None
            self.names = []
            for root, dirs, files in os.walk(self.path):
                dirs.sort()
                for f in sorted(files):
                    n = os.path.relpath(os.path.join(root, f), self.path).replace(os.sep, "/")
                    if not _junk(n):
                        self.names.append(n)

    def read(self, name):
        """Bytes of one member."""
        if self.zf is not None:
            return self.zf.read(name)
        with open(os.path.join(self.path, name), "rb") as f:
            return f.read()

    def copy(self, name, dest):
        """Write one member to ``dest`` unchanged."""
        if self.zf is not None:
            with self.zf.open(name) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
        else:
            shutil.copyfile(os.path.join(self.path, name), dest)

    def close(self):
        """Close the zip, if any."""
        if self.zf is not None:
            self.zf.close()

    def __repr__(self):
        """Kind and path."""
        return f"Source({'zip' if self.is_zip else 'folder'}: {self.path!r})"


def open_sources(path):
    """The input itself, and for a folder also every zip directly inside it.

    Parameters
    ----------
    path : str
        Zip file or folder.

    Returns
    -------
    list of Source
    """
    path = os.path.expanduser(str(path))
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    out = [Source(path)]
    if os.path.isdir(path):
        for f in sorted(os.listdir(path)):
            p = os.path.join(path, f)
            if f.lower().endswith(".zip") and not f.startswith(".") and os.path.isfile(p):
                try:
                    out.append(Source(p))
                except zipfile.BadZipFile:
                    pass
    return out


def read_table(raw, columns):
    """
    Cleaned csv bytes -> DataFrame with the wanted columns (as strings).

    Blank lines before the header are skipped. After the header, the first blank line or
    repeated header line starts a second copy of the same track (a broken export); the file is
    cut there and the first copy wins. Every other row is kept, duplicates included.

    Parameters
    ----------
    raw : bytes
        File contents.
    columns : sequence of str
        Columns that must be present.

    Returns
    -------
    (DataFrame or None, bool)
        The table (None when the columns are missing, e.g. an error text instead of data, or
        when there are no rows), and whether a second copy was cut off.
    """
    raw = raw.replace(b"\r\n", b"\n").lstrip(b"\n")
    nl = raw.find(b"\n")
    header = raw if nl < 0 else raw[:nl]
    body = b"" if nl < 0 else raw[nl + 1:].rstrip(b"\n")
    names = [c.strip().strip('"') for c in header.decode("utf-8", "replace").split(",")]
    if not all(c in names for c in columns):
        return None, False
    while body.startswith(b"\n") or body == header or body.startswith(header + b"\n"):
        body = body[1:] if body.startswith(b"\n") else body[len(header) + 1:]   # nothing before them to repeat
    cuts = [p for p in (body.find(b"\n\n"), body.find(b"\n" + header + b"\n")) if p >= 0]
    if body.endswith(b"\n" + header):
        cuts.append(len(body) - len(header) - 1)
    cut = bool(cuts)
    if cut:
        body = body[:min(cuts)]
    if not body.strip():
        return None, cut
    df = pd.read_csv(io.BytesIO(header + b"\n" + body), usecols=list(columns), dtype=str,
                     keep_default_na=False, engine="c")
    return df, cut


_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %I:%M:%S %p", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S")


def to_seconds(col):
    """
    Datetime strings (wall clock, no offset) -> int64 seconds; unparseable -> marked invalid.

    The fixed formats are tried first (fast); only rows still unparsed go to the slow mixed parser.

    Parameters
    ----------
    col : pandas.Series of str

    Returns
    -------
    (ndarray of int64, ndarray of bool)
        Seconds and a validity mask.
    """
    s = col.str.strip().str.strip('"')
    t = pd.to_datetime(s, format=_FORMATS[0], errors="coerce")
    for fmt in _FORMATS[1:]:
        miss = t.isna() & (s != "")
        if not miss.any():
            break
        t[miss] = pd.to_datetime(s[miss], format=fmt, errors="coerce")
    miss = t.isna() & (s != "")
    if miss.any():
        t[miss] = pd.to_datetime(s[miss], format="mixed", errors="coerce")
    ok = t.notna().to_numpy().copy()
    sec = np.zeros(len(t), np.int64)
    sec[ok] = t[ok].to_numpy().astype("datetime64[s]").astype(np.int64)
    return sec, ok


def to_numbers(col):
    """Strings -> float64, NaN where not a number."""
    return pd.to_numeric(col, errors="coerce").to_numpy(np.float64)


class Records:
    """Records of one track: ``t0``, ``t1`` (int64 seconds) and ``value`` (float64)."""

    def __init__(self):
        """Start empty."""
        self.parts = []

    def add(self, t0, t1, value, first_wins=False):
        """
        Add records. With ``first_wins``, records whose ``t0`` is already present from an
        earlier ``add`` are dropped (the same data in a second file). Duplicates inside one
        call are always kept.
        """
        t0, t1, value = np.asarray(t0, np.int64), np.asarray(t1, np.int64), np.asarray(value, np.float64)
        ok = np.isfinite(value)
        t0, t1, value = t0[ok], t1[ok], value[ok]
        dropped = 0
        if first_wins and self.parts:
            seen = np.concatenate([p[0] for p in self.parts])
            new = ~np.isin(t0, seen)
            dropped = int((~new).sum())
            t0, t1, value = t0[new], t1[new], value[new]
        if len(t0):
            self.parts.append((t0, t1, value))
        return dropped

    def arrays(self):
        """Concatenated ``t0``, ``t1``, ``value``."""
        if not self.parts:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float64)
        return tuple(np.concatenate([p[k] for p in self.parts]) for k in range(3))

    def __len__(self):
        """Number of records."""
        return sum(len(p[0]) for p in self.parts)


def sample_npz(records, platform, device, dtype="uint8"):
    """
    Records of one sample -> npz dict on a week-padded day grid (Monday to Sunday).

    ``steps`` is always present (all zeros when the sample has none). ``sleep``, ``bpm`` and
    the daily ``rhr``, ``hrv``, ``weight`` (median per day) are present when they have data.
    ``metadata`` holds only ``platform`` and ``device``.

    Parameters
    ----------
    records : dict
        Track name -> :class:`Records`.
    platform, device : str
        Metadata values.
    dtype : {"uint8", "uint16"}
        Type of ``steps``, ``bpm``, ``rhr``, ``hrv`` and ``weight``. ``sleep`` is uint8.

    Returns
    -------
    (dict or None, dict)
        The npz dict (None when no track has any record) and info: ``first_day``,
        ``last_day``, ``n_days``, ``long_records`` (cut to 24 h).
    """
    dtype = grid.uint_dtype(dtype)
    arrays = {k: records[k].arrays() for k in TRACKS if k in records and len(records[k])}
    daily = {k: records[k].arrays() for k in DAILY if k in records and len(records[k])}
    if not arrays and not daily:
        return None, {}
    spans = list(arrays.values()) + list(daily.values())
    first = min(int(t0.min()) for t0, _, _ in spans)
    last = max(int(max(t0.max(), t1.max() - 1)) for t0, t1, _ in spans)
    first_day, last_day = int(grid.seconds_to_ordinal(first)), int(grid.seconds_to_ordinal(last))
    idate = grid.make_idate(first_day, last_day)
    data = {"idate": idate}
    for k in TRACKS:
        if k in arrays:
            t0, t1, v = arrays[k]
            x = grid.render(k, t0, t1, v, np.zeros(len(t0), np.int32), idate)
            data[k] = grid.to_uint(x, "uint8" if k == "sleep" else dtype)
        elif k == "steps":
            data[k] = np.zeros((len(idate), grid.MIN_PER_DAY), dtype)
    for k, (t0, _, v) in daily.items():              # daily median, same dtype rule as steps and bpm
        data[k] = grid.to_uint(grid.daily(t0, v, idate), dtype)
    data = {k: data[k] for k in export.NPZ_KEYS if k in data}
    data["metadata"] = export.metadata_json({"platform": platform or UNKNOWN, "device": device or UNKNOWN})
    long_records = sum(int(((t1 - t0) > grid.SEC_PER_DAY).sum()) for t0, t1, _ in arrays.values())
    info = {"first_day": dt.date.fromordinal(first_day).isoformat(),
            "last_day": dt.date.fromordinal(last_day).isoformat(),
            "n_days": len(idate), "long_records": long_records}
    return data, info


class Dataset:
    """
    One dataset reader. Subclasses set ``key`` and ``name`` and implement :meth:`detect`,
    :meth:`samples`, :meth:`is_bulk` and :meth:`read_sample`.

    Parameters
    ----------
    sources : list of Source
        The input and, for a folder, the zips directly inside it.
    """

    key = None
    name = None
    # Extra ``userdata.csv`` columns after ``UID``, filled from :meth:`sample_fields`
    userdata_columns = ()
    # Note key -> sentence for ``Parsing.log``
    note_text = {
        "records longer than 24 h cut to 24 h": "records longer than 24 h were cut to their first 24 h",
        "unreadable or empty file": "files with an error text instead of data, or with no rows, were treated as missing",
    }

    def __init__(self, sources):
        """Keep the sources; subclasses index them."""
        self.sources = sources

    def sample_fields(self, sample):
        """Extra per-sample values for ``userdata.csv`` (see :attr:`userdata_columns`)."""
        return {}

    def labels(self):
        """Sample id -> ``{label type: ISO date}`` from the dataset's own label files."""
        return {}

    def device_name(self, device):
        """Device name for ``userdata.csv``, without the platform part."""
        return device

    def methods(self, run):
        """Dataset-specific lines of ``Parsing.log``: sources, citation, rules."""
        return []

    @classmethod
    def detect(cls, sources):
        """True when the sources hold this dataset."""
        raise NotImplementedError

    @property
    def samples(self):
        """Sample ids, sorted."""
        raise NotImplementedError

    def is_bulk(self, name):
        """True when a member holds bulk records (steps, sleep, bpm, …) of this dataset."""
        raise NotImplementedError

    def read_sample(self, sample):
        """
        Records of one sample.

        Returns
        -------
        (dict, str, str, Counter)
            Track -> :class:`Records`, platform, device, and notes (problems found).
        """
        raise NotImplementedError

    def sample_data(self, sample, dtype="uint8"):
        """npz dict of one sample (None when it has no data) and its summary row."""
        records, platform, device, notes = self.read_sample(sample)
        data, info = sample_npz(records, platform, device, dtype)
        tracks = [k for k in TRACKS if k in records and len(records[k])]
        if data is None:
            status = "empty"
        elif "steps" not in tracks:
            status = "no_steps"
        else:
            status = "ok"
        if info.get("long_records"):
            notes["records longer than 24 h cut to 24 h"] += info["long_records"]
        days = {k: int((data[k] > 0).any(axis=1).sum()) if data is not None and k in data else 0 for k in TRACKS}
        row = {"sample": sample, "status": status, "platform": platform or UNKNOWN, "device": device or UNKNOWN,
               "tracks": tracks, **{k: info.get(k) for k in ("first_day", "last_day", "n_days")},
               **{f"days_{k}": v for k, v in days.items()}, **self.sample_fields(sample), "notes": dict(notes)}
        return data, row

    def write_userdata(self, out_dir, rows):
        """
        ``OUT/userdata.csv``, ``;``-separated, one row per written npz: ``UID``, the dataset's
        extra columns, ``Device``, ``Ndays``, ``Nsteps``, ``Nsleep``, ``Nbpm`` (days with non-zero
        values) and ``Labels`` (JSON ``{label type: date}``).
        """
        labels = self.labels()
        cols = ["UID", *self.userdata_columns, "Device", "Ndays", "Nsteps", "Nsleep", "Nbpm", "Labels"]
        path = os.path.join(out_dir, USERDATA)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=";", lineterminator="\n")       # standard quoting keeps the JSON intact
            w.writerow(cols)
            for r in rows:
                if r["status"] == "empty":
                    continue
                w.writerow([r["sample"], *(r.get(c, "") for c in self.userdata_columns), self.device_name(r["device"]),
                            r["n_days"], r["days_steps"], r["days_sleep"], r["days_bpm"],
                            json.dumps(labels.get(r["sample"], {}), ensure_ascii=False)])
        return path

    def stats_lines(self, rows, labels):
        """
        Markdown table of samples, track coverage, labels, long records and cleaning for ``rows``.
        Used for the whole run and, by datasets with parts (phases, waves), for each part.
        """
        written = [r for r in rows if r["status"] != "empty"]
        status = Counter(r["status"] for r in rows)
        long_key = "records longer than 24 h cut to 24 h"
        L = ["| Item | Count |", "|---|---:|",
             f"| samples found | {len(rows)} |",
             f"| npz written | {len(written)} |",
             f"| … with step records | {status.get('ok', 0)} |",
             f"| … with all-zero steps (heart rate or sleep only) | {status.get('no_steps', 0)} |",
             f"| not written (no records at all) | {status.get('empty', 0)} |"]
        for k in TRACKS:
            L.append(f"| samples with {k} data | {sum(r[f'days_{k}'] > 0 for r in written)} |")
        L.append(f"| days in npz (all samples) | {sum(r['n_days'] for r in written)} |")
        for k in TRACKS:
            L.append(f"| days with {k} data | {sum(r[f'days_{k}'] for r in written)} |")
        n_long = [r["notes"].get(long_key, 0) for r in written]
        L.append(f"| samples with records longer than 24 h (cut to 24 h) | {sum(n > 0 for n in n_long)} "
                 f"({sum(n_long)} records) |")
        lab = Counter(k for r in written for k in labels.get(r["sample"], {}))
        L.append(f"| samples with any label | {sum(bool(labels.get(r['sample'])) for r in written)} |")
        for k, v in sorted(lab.items()):
            L.append(f"| … label `{k}` | {v} |")
        if written:
            L.append(f"| dates covered (as given in the dataset) | {min(r['first_day'] for r in written)} … "
                     f"{max(r['last_day'] for r in written)} |")
        notes = Counter()
        for r in rows:
            notes.update({k: v for k, v in r["notes"].items() if k != long_key})
        for k, v in sorted(notes.items()):
            L.append(f"| cleaning: {self.note_text.get(k, k)} | {v} |")
        plat = Counter((r["platform"], r["device"]) for r in written)
        L += ["", "| Platform | Device | Samples |", "|---|---|---:|"]
        L += [f"| {p} | {d} | {n} |" for (p, d), n in plat.most_common()]
        empty = [r for r in rows if r["status"] == "empty"]
        if empty:
            L += ["", "Not written:"]
            L += [f"- `{r['sample']}`: " + ("; ".join(f"{k} ({v})" for k, v in r["notes"].items()) or "no records")
                  for r in empty]
        return L

    def write_log(self, out_dir, run):
        """``OUT/parse_log.md``: everything needed to describe the conversion in a methods section."""
        import mhealthdata
        rows = run["samples"]
        labels = self.labels()
        L = [f"# {self.name}: conversion to mhealthdata npz", "",
             "| | |", "|---|---|",
             f"| Date | {dt.datetime.now().isoformat(timespec='seconds')} |",
             f"| Software | mhealthdata {mhealthdata.__version__} (<https://github.com/timpyrkov/mhealthdata>), "
             f"dataset key `{self.key}` |",
             f"| Input | `{tilde(self.sources[0].path)}` |",
             f"| Output | `{tilde(run['out_dir'])}` |",
             f"| Run time | {run['seconds']} s{' (subset run)' if run.get('subset') else ''} |", ""]
        L += self.methods(run)
        L += ["", "## All samples", ""] + self.stats_lines(rows, labels)
        L += ["", "## Output format", "",
              f"- One compressed npz per sample: `{NPZ_DIR}/<sample id>.npz` ({run['npz_files']} files).",
              "- `idate` (N,) int: day ordinals (`date.toordinal()`, 1 = 0001-01-01). The grid is padded to whole "
              "weeks, Monday to Sunday, with at least one extra day before and after the data.",
              f"- `steps` (N, 1440) {run['dtype']}: steps per minute; always present (all zeros when the sample has none).",
              f"- `bpm` (N, 1440) {run['dtype']}: mean heart rate per minute, when present.",
              f"- `rhr`, `hrv`, `weight` (N,) {run['dtype']}: daily median, when present. Same range as `steps`.",
              "- `sleep` (N, 1440) uint8, when present: 0 none, 1 awake, 2 in bed / unknown, 3 REM, 4 restless, "
              "5 light, 6 asleep, 7 deep; where records overlap, the most detailed stage is kept.",
              "- `metadata`: JSON with `platform` and `device` only. No time-zone arrays are written.",
              f"- Values are rounded and clipped to the {run['dtype']} range; 0 means no data.",
              "- Interval records (start, end, count) are spread evenly over the minutes they cover. Point records "
              "(heart rate) fall into their minute and are averaged with the other points of that minute.",
              f"- `{USERDATA}`: `;`-separated, one row per npz: `UID`, "
              + "".join(f"`{c}`, " for c in self.userdata_columns)
              + "`Device` (without the platform), `Ndays` (days in the npz), `Nsteps` / `Nsleep` / `Nbpm` (days "
              "with non-zero values), `Labels` (JSON `{label type: ISO date}` from the dataset's label files, "
              "ordered by date; a type with several dates has a list).", ""]
        L += ["## Files copied unchanged to the output folder", ""]
        L += [f"- `{c}`" for c in run["copied"]] or ["- none (subset run)" if run.get("subset") else "- none"]
        path = os.path.join(out_dir, LOGFILE)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(L) + "\n")
        return path

    def extra_files(self):
        """Non-bulk documents to copy: ``(source, member)`` pairs, one per file name."""
        seen, out = set(), []
        for src in self.sources:
            for n in src.names:
                base = n.rsplit("/", 1)[-1]
                if os.path.splitext(base)[1].lower() in DOC_EXT and not self.is_bulk(n) and base not in seen:
                    seen.add(base)
                    out.append((src, n))
        return out

    def save(self, out_dir, dtype="uint8", samples=None, progress=False):
        """
        Write ``OUT/dailynpz/<sample>.npz`` for each sample and copy the non-bulk files to ``OUT/``.

        Parameters
        ----------
        out_dir : str
            Output folder.
        dtype : {"uint8", "uint16"}, default "uint8"
            Type of ``steps``, ``bpm``, ``rhr``, ``hrv`` and ``weight``. ``sleep`` is uint8.
        samples : sequence of str, optional
            Only these samples. Non-bulk files are copied only for a full run.
        progress : bool, default False
            Show a progress bar.

        Returns
        -------
        dict
            Summary: counts by status, notes, files written, one row per sample.
        """
        t = time.time()
        grid.uint_dtype(dtype)
        out_dir = os.path.expanduser(str(out_dir))
        npz_dir = os.path.join(out_dir, NPZ_DIR)
        os.makedirs(npz_dir, exist_ok=True)
        todo = list(self.samples) if samples is None else list(samples)
        unknown = sorted(set(todo) - set(self.samples))
        if unknown:
            raise KeyError(f"unknown samples {unknown[:5]}{' …' if len(unknown) > 5 else ''}")
        it = todo
        if progress:
            from tqdm import tqdm
            it = tqdm(todo, desc=self.key, unit="sample")
        rows, notes = [], Counter()
        for s in it:
            data, row = self.sample_data(s, dtype)
            if data is not None:
                export.save_npz(os.path.join(npz_dir, f"{s}.npz"), data)
            rows.append(row)
            notes.update(row["notes"])
        copied = []
        if samples is None:
            for src, n in self.extra_files():
                base = n.rsplit("/", 1)[-1]
                src.copy(n, os.path.join(out_dir, base))
                copied.append(base)
        status = Counter(r["status"] for r in rows)
        run = {"dataset": self.key, "name": self.name, "out_dir": out_dir, "dtype": grid.uint_dtype(dtype).name,
               "n_samples": len(rows), "status": dict(status), "notes": dict(notes),
               "npz_files": sum(r["status"] != "empty" for r in rows), "copied": copied,
               "subset": samples is not None, "samples": rows}
        run["userdata"] = self.write_userdata(out_dir, rows)
        run["seconds"] = round(time.time() - t, 1)
        run["log"] = self.write_log(out_dir, run)
        return run

    def close(self):
        """Close every source."""
        for s in self.sources:
            s.close()
