# -*- coding: utf-8 -*-
"""
Stanford COVID-19 Wearables (Snyder lab), Phase 1 and Phase 2.

- Phase 1 (Mishra et al., Nat Biomed Eng 2020): ``<ID>[_<part>]_(steps|hr|sleep)[_longterm].csv``,
  Fitbit only. Steps per minute, heart rate every ~5 s, sleep stages with durations.
- Phase 2 (Alavi et al., Nat Med 2022): ``<ID>/Orig_(Fitbit|NonFitbit)_(ST|HR).csv``. Fitbit
  steps per minute and heart rate; other devices give step intervals and heart-rate points
  with a ``device`` column (``HK …`` = Apple Health, ``GF-…`` = Google Fit).

Times are local wall clock (no offset) and the dates are shifted (de-identification).
Rules (see PLAN.md, section 1):

- An ``_longterm`` file holds every row of its regular file: when present it is used instead.
- Several parts of one participant (``AA0HAI1_1/2/3``) are merged; rows already present in
  an earlier part are dropped (first wins).
- A file that holds its whole track twice (blank line and repeated header in the middle) is
  cut at the second copy. Every other duplicate (DST fall-back, close pairs) is kept.
- Files with an error text instead of data, and empty files, count as missing.
- Negative step intervals are dropped; records longer than 24 h are cut to 24 h, as for platforms.
"""

import io
import os
import re
import warnings
from collections import Counter

import numpy as np
import pandas as pd

from mhealthdata.fitbit import SLEEP_LEVELS
from mhealthdata.datasets.base import Dataset, Records, read_table, to_seconds, to_numbers, tilde, UNKNOWN

P1 = re.compile(r"(?:^|/)(?P<id>[A-Z0-9]{7})(?:_(?P<part>\d+))?_(?P<kind>steps|hr|sleep)(?P<lt>_longterm)?\.csv$")
P2 = re.compile(r"(?:^|/)(?P<id>P\d+)/Orig_(?P<brand>Fitbit|NonFitbit)_(?P<kind>ST|HR)\.csv$")
USERDATA = re.compile(r"(?:^|/)COVID-19-Phase([12])-userdata\.csv$")
# Supplementary xlsx sheets with label dates: sheet -> (id column, label columns)
LABEL_SHEETS = {
    "SuppTab1_symptom_dates": ("id", ("type",)),                                   # media-1.xlsx
    "SuppTable3_Fig2a_COVID-19": ("ParticipantID", ("Symptom_dates", "covid_diagnosis_dates", "recovery_dates")),
    "SuppTable4_Fig2a_Illnesses": ("ParticipantID", ("shift_sick_start", "shift_sick_end")),
    # Phase 2: Nature Medicine Source Data Fig. 4 (41591_2021_1593_MOESM3_ESM.xlsx), the 84 COVID-19 positives
    "SourceData_COVID19_Positives": ("Participant ID", ("COVID-19 Test Date", "COVID-19 Symptom Onset")),
}
FITBIT = "Fitbit"
PLATFORM_PREFIX = (("HK ", "AppleHealth"), ("GF-", "GoogleHealth"))


def _where(src, members):
    """Folder (or zip) that holds the matched members, for the log."""
    if src.is_zip:
        return src.path
    dirs = [os.path.dirname(n) for n, _ in members]
    common = os.path.commonpath(dirs) if all(dirs) else ""
    return os.path.join(src.path, common) if common else src.path


def _file_kind(m):
    """File-name pattern of one data file, for the counts in the log."""
    if "brand" in m.groupdict():
        return f"Orig_{m['brand']}_{m['kind']}.csv"
    return f"<ID>{'_<part>' if m['part'] else ''}_{m['kind']}{'_longterm' if m['lt'] else ''}.csv"


def platform_of(device):
    """Platform from a Phase 2 device label: ``HK …`` Apple Health, ``GF-…`` Google Health, else N/A."""
    for prefix, platform in PLATFORM_PREFIX:
        if device and device.startswith(prefix):
            return platform
    return UNKNOWN


class StanfordCovid(Dataset):
    """Stanford COVID-19 Wearables, Phase 1 and/or Phase 2, from zips or folders."""

    key = "stanfordcovid"
    name = "Stanford COVID-19 Wearables (Snyder lab)"
    userdata_columns = ("Phase",)
    note_text = {
        **Dataset.note_text,
        "second copy of the track cut off": "files holding their whole track twice (a blank line and a repeated "
                                            "header in the middle) were cut at the second copy; the first copy was kept",
        "rows already in an earlier part dropped": "rows of a later part file (<ID>_2, <ID>_3) whose timestamp was "
                                                   "already in an earlier part of the same participant were dropped",
        "negative step intervals dropped": "step intervals that end before they start were dropped",
    }

    @classmethod
    def detect(cls, sources):
        """True when any source holds Phase 1 or Phase 2 files."""
        return any(P1.search(n) or P2.search(n) for s in sources for n in s.names)

    def __init__(self, sources):
        """Pick one source per phase (a zip wins over a folder) and index the files of each sample."""
        super().__init__(sources)
        self.files = {}
        self.phase_source = {}
        self.phase_skipped = {}
        self.phase_files = {}
        for phase, rx in ((1, P1), (2, P2)):
            hits = [(s, [(n, m) for n in s.names for m in [rx.search(n)] if m]) for s in sources]
            hits = [(s, h) for s, h in hits if h]
            if not hits:
                continue
            src, members = max(hits, key=lambda x: (x[0].is_zip, len(x[1])))
            self.phase_source[phase] = (src, len(members))
            self.phase_skipped[phase] = [(_where(s, h), len(h)) for s, h in hits if s is not src]
            self.phase_files[phase] = Counter(_file_kind(m) for _, m in members)
            for n, m in members:
                f = self.files.setdefault(m["id"], {"phase": phase, "src": src, "steps": [], "hr": [], "sleep": []})
                kind = {"ST": "steps", "HR": "hr"}.get(m["kind"], m["kind"])
                if phase == 1:
                    f[kind].append((bool(m["lt"]), int(m["part"] or 0), n))
                else:
                    f[kind].append((m["brand"] != FITBIT, 0, n, m["brand"]))
        for f in self.files.values():
            for kind in ("steps", "hr", "sleep"):
                items = f[kind]
                if f["phase"] == 1 and any(lt for lt, *_ in items):
                    items = [x for x in items if x[0]]       # longterm holds every row of the regular file
                f[kind] = sorted(items)

    @property
    def samples(self):
        """Participant ids of every phase found."""
        return sorted(self.files)

    def is_bulk(self, name):
        """Phase 1 or Phase 2 data file."""
        return bool(P1.search(name) or P2.search(name))

    def sample_fields(self, sample):
        """``Phase-1`` or ``Phase-2``."""
        return {"Phase": f"Phase-{self.files[sample]['phase']}"}

    def device_name(self, device):
        """Device without its platform prefix: ``HK Apple Watch`` -> ``Apple Watch``, ``GF-GoogleFit`` -> ``GoogleFit``."""
        for prefix, _ in PLATFORM_PREFIX:
            if device.startswith(prefix):
                return device[len(prefix):].strip()
        return device

    def label_files(self):
        """``(phase, source, member)`` of the userdata csv files found next to the data."""
        out = {}
        for s in self.sources:
            for n in s.names:
                m = USERDATA.search(n)
                if m:
                    out.setdefault(int(m.group(1)), (s, n))
        return out

    def label_sheets(self):
        """``(source, member, sheet)`` of the supplementary xlsx sheets that hold label dates."""
        out, seen = [], set()
        for s in self.sources:
            for n in s.names:
                base = n.rsplit("/", 1)[-1]
                if not base.lower().endswith(".xlsx") or base in seen:
                    continue
                seen.add(base)
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)     # openpyxl: unknown xlsx extensions
                        sheets = pd.ExcelFile(io.BytesIO(s.read(n))).sheet_names
                except Exception:
                    continue
                out += [(s, n, sh) for sh in sheets if sh in LABEL_SHEETS]
        return out

    def labels(self):
        """
        Sample id -> ``{label type: ISO date or list of dates}``, ordered by date. Cached.

        Sources, when present next to the data:

        - ``COVID-19-Phase1-userdata.csv`` (``"id";"type";"datetime"``, ``DD.MM.YYYY H:MM``):
          ``COVID-19`` / ``Healthy`` / ``Non-COVID-19`` with its date.
        - ``COVID-19-Phase2-userdata.csv``: ``Covid-19TestDate`` and ``SymptomOnset`` (``-`` = none).
        - Supplementary xlsx sheets (Phase 1 participants only), see :data:`LABEL_SHEETS`:
          ``SuppTab1_symptom_dates`` (``id, type, datetime``; same content as the Phase 1 userdata csv),
          ``SuppTable3_Fig2a_COVID-19`` (``Symptom_dates``, ``covid_diagnosis_dates``,
          ``recovery_dates``, lists of dates per participant) and ``SuppTable4_Fig2a_Illnesses``
          (``shift_sick_start``, ``shift_sick_end`` of self-reported illness episodes).

        Labels of part ids (``AA0HAI1_1``) go to the merged sample (``AA0HAI1``). A label type with
        several different dates gets a sorted list of dates.
        """
        if getattr(self, "_labels", None) is not None:
            return self._labels
        found = {}

        def put(uid, typ, day):
            uid = str(uid).strip()
            base = uid.split("_", 1)[0]                       # AA0HAI1_1, AA0HAI1_Illness_1 -> AA0HAI1
            if uid not in self.files and base in self.files:
                uid = base
            if uid and day:
                found.setdefault(uid, {}).setdefault(str(typ).strip(), set()).add(day)

        def iso(values, fmt=None):
            t = pd.to_datetime(pd.Series(values, dtype=str).str.strip(), format=fmt, errors="coerce")
            return [d.date().isoformat() if pd.notna(d) else None for d in t]

        for phase, (src, name) in sorted(self.label_files().items()):
            raw = src.read(name).decode("utf-8-sig", "replace")
            if phase == 1:
                df = pd.read_csv(io.StringIO(raw), sep=";", dtype=str, keep_default_na=False)
                for uid, typ, day in zip(df["id"], df["type"], iso(df["datetime"], "%d.%m.%Y %H:%M")):
                    put(uid, typ, day)
            else:
                df = pd.read_csv(io.StringIO(raw), dtype=str, keep_default_na=False)
                for col in ("Covid-19TestDate", "SymptomOnset"):
                    for uid, day in zip(df["ID"], iso(df[col], "%Y-%m-%d")):
                        put(uid, col, day)
        books = {}
        for src, name, sheet in self.label_sheets():
            book = books.get(name) or books.setdefault(name, pd.ExcelFile(io.BytesIO(src.read(name))))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                raw = pd.read_excel(book, sheet_name=sheet, header=None, dtype=str).fillna("")
            id_col, cols = LABEL_SHEETS[sheet]
            hdr = next((i for i in range(min(len(raw), 20)) if id_col in raw.iloc[i].str.strip().tolist()), None)
            if hdr is None:
                continue
            df = raw.iloc[hdr + 1:].copy()
            df.columns = raw.iloc[hdr].str.strip()
            for typ_col in cols:
                if typ_col == "type":                         # SuppTab1: the type column names the label
                    for uid, typ, day in zip(df[id_col], df["type"], iso(df["datetime"].str[:19])):
                        put(uid, typ, day)
                    continue
                for uid, cell in zip(df[id_col], df[typ_col]):
                    for day in re.findall(r"\d{4}-\d{2}-\d{2}", cell):    # "[Timestamp('2026-07-14 00:00:00'), …]"
                        put(uid, typ_col, day)
        self._labels = {uid: {k: (sorted(v) if len(v) > 1 else next(iter(v)))
                              for k, v in sorted(d.items(), key=lambda kv: min(kv[1]))}
                        for uid, d in found.items()}
        return self._labels

    def extra_files(self):
        """Non-bulk documents to copy, without the xlsx supplementary tables (their labels go to userdata.csv)."""
        return [(s, n) for s, n in super().extra_files() if not n.lower().endswith((".xlsx", ".xls"))]

    def _label_text(self, lf):
        """Where the label dates came from, for the log."""
        parts = [f"`{n.rsplit('/', 1)[-1]}`" for _, (_, n) in sorted(lf.items())]
        sheets = self.label_sheets()
        what = {"SuppTab1_symptom_dates": "label type `COVID-19` / `Healthy` / `Non-COVID-19` with its date",
                "SuppTable3_Fig2a_COVID-19": "`Symptom_dates`, `covid_diagnosis_dates`, `recovery_dates`",
                "SuppTable4_Fig2a_Illnesses": "`shift_sick_start`, `shift_sick_end` of self-reported illness episodes",
                "SourceData_COVID19_Positives": "Phase 2 COVID-19 positives: `COVID-19 Test Date`, "
                                                "`COVID-19 Symptom Onset` (`-` = none)"}
        parts += [f"`{n.rsplit('/', 1)[-1]}`, sheet `{sh}` ({what[sh]})" for _, n, sh in sheets]
        if not parts:
            return "no label files next to the data, so `Labels` are empty."
        text = "; ".join(parts) + ". Label names are the column or type names of these sources. "
        if sheets:
            text += ("Label dates are day-level and use the same shifted (de-identified) calendar as the data; "
                     "the xlsx files themselves are not copied. ")
        labelled = {self.files[u]["phase"] for u in self.labels() if u in self.files}
        for phase in sorted(set(self.phase_source) - labelled):
            text += f"No labels were found for Phase {phase} participants. "
        if 2 in labelled:
            text += ("Phase 2 labels exist only for the COVID-19-positive participants; no public label file "
                     "covers the other Phase 2 participants.")
        return text.strip()

    def methods(self, run):
        """Dataset, sources, the rules applied and one section per phase, as markdown for ``parse_log.md``."""
        rows = run["samples"]
        labels = self.labels()
        lf = self.label_files()
        L = ["## Dataset", "",
             "Stanford COVID-19 Wearables Project (Snyder lab, Stanford University).", "",
             "- Phase 1: Mishra T. et al. Pre-symptomatic detection of COVID-19 from smartwatch data. "
             "*Nature Biomedical Engineering* 4, 1208–1220 (2020).",
             "- Phase 2: Alavi A. et al. Real-time alerting system for COVID-19 and other stress events using "
             "wearable data. *Nature Medicine* 28, 175–184 (2022).", "",
             "**Dates are de-identified.** The data providers shifted the dates of every participant, so the "
             "calendar dates in the files (and in the npz `idate`) are not the real dates, and weekdays are not "
             "real weekdays. Durations, the order of events and the time of day are kept, and the label dates "
             "appear to use the same shifted calendar as the data. Timestamps are local wall-clock times without a time zone; they are used as "
             "they are, and no time-zone correction is applied.", "",
             "**Labels** (`userdata.csv`, column `Labels`): " + self._label_text(lf), "",
             "## Conversion rules", "",
             "- Both 24-hour and 12-hour (AM/PM) time formats are read.",
             "- Repeated timestamps (e.g. the repeated hour at the end of daylight saving time, or close duplicate "
             "heart-rate points) are kept: steps in the same minute are summed, heart rate is averaged.",
             "- A file that holds its whole track twice (a blank line and a repeated header in the middle) is cut "
             "at the second copy; the first copy is kept.",
             "- Files with an error text instead of data (e.g. `BigQuery error in query operation`) and files with "
             "no rows are treated as missing.",
             "- Step intervals that end before they start are dropped; records longer than 24 h are cut to "
             "their first 24 h.",
             "- Sleep stages: wake/awake → 1, unknown → 2, rem → 3, restless → 4, light → 5, asleep → 6, deep → 7.",
             "- `platform`: Fitbit for Fitbit files; AppleHealth for devices written `HK …` (HealthKit); "
             "GoogleHealth for `GF-…` (Google Fit, now Google Health); N/A otherwise. `device`: as written in "
             "the files (Fitbit files have no device column: device = Fitbit).",
             "- A participant with heart rate or sleep but no step records gets an all-zero `steps` array; "
             "a participant with no records at all gets no npz."]
        details = {
            1: ["Files `<ID>[_<part>]_(steps|hr|sleep)[_longterm].csv` (quoted csv): Fitbit steps per minute, "
                "heart rate every ~5 s, and sleep stages with their duration.",
                "When an `_longterm` file exists it is read instead of the regular file (it contains every row "
                "of it). Part files of one participant (`<ID>_1`, `_2`, `_3`) are merged into one sample; rows "
                "already present in an earlier part are dropped."],
            2: ["Files `<ID>/Orig_Fitbit_(ST|HR).csv`: Fitbit steps per minute (minutes with zero steps are not "
                "listed) and heart rate every ~5 s. Files `<ID>/Orig_NonFitbit_(ST|HR).csv`: step intervals "
                "(start, end, steps) and heart-rate points with the device name as written by the study "
                "(e.g. `HK Apple Watch`, `GF-GoogleFit`).",
                "No sleep data in this phase."],
        }
        for phase in (1, 2):
            L += ["", f"## Phase {phase}", ""]
            if phase not in self.phase_source:
                L.append("Not present in the input.")
                continue
            src, n = self.phase_source[phase]
            L.append(f"- Source read: `{tilde(src.path)}` ({'zip' if src.is_zip else 'folder'}, {n} data files)")
            for where, m in self.phase_skipped.get(phase, []):
                L.append(f"- Not read (same files; the zip is preferred): `{tilde(where)}` ({m} data files)")
            L.append("- Data files: " + ", ".join(f"{v} `{k}`" for k, v in sorted(self.phase_files[phase].items())))
            L += [f"- {d}" for d in details[phase]]
            L += [""] + self.stats_lines([r for r in rows if r.get("Phase") == f"Phase-{phase}"], labels)
        return L

    def read_sample(self, sample):
        """Steps, heart rate and (Phase 1) sleep of one participant."""
        f = self.files[sample]
        src = f["src"]
        recs = {"steps": Records(), "bpm": Records(), "sleep": Records()}
        notes = Counter()
        devices = {"steps": Counter(), "bpm": Counter()}
        brands = set()

        def load(name, columns):
            df, cut = read_table(src.read(name), columns)
            if cut:
                notes["second copy of the track cut off"] += 1
            if df is None:
                notes["unreadable or empty file"] += 1
            return df

        def add(track, t0, t1, v):
            if len(recs[track]):
                n = recs[track].add(t0, t1, v, first_wins=True)
                if n:
                    notes["rows already in an earlier part dropped"] += n
            else:
                recs[track].add(t0, t1, v)

        for item in f["steps"]:
            name = item[2]
            nonfitbit = f["phase"] == 2 and item[3] != FITBIT
            if f["phase"] == 2:
                brands.add(item[3])
            if nonfitbit:
                df = load(name, ("device", "start_datetime", "end_datetime", "steps"))
                if df is None:
                    continue
                t0, ok0 = to_seconds(df["start_datetime"])
                t1, ok1 = to_seconds(df["end_datetime"])
                v = to_numbers(df["steps"])
                ok = ok0 & ok1
                neg = ok & (t1 < t0)
                if neg.any():
                    notes["negative step intervals dropped"] += int(neg.sum())
                ok &= ~neg
                devices["steps"].update(df["device"][ok].str.strip())
                add("steps", t0[ok], t1[ok], v[ok])
            else:
                df = load(name, ("datetime", "steps"))
                if df is None:
                    continue
                t0, ok = to_seconds(df["datetime"])
                add("steps", t0[ok], t0[ok] + 60, to_numbers(df["steps"])[ok])
        for item in f["hr"]:
            name = item[2]
            nonfitbit = f["phase"] == 2 and item[3] != FITBIT
            if f["phase"] == 2:
                brands.add(item[3])
            cols = ("device", "datetime", "heartrate") if nonfitbit else ("datetime", "heartrate")
            df = load(name, cols)
            if df is None:
                continue
            t0, ok = to_seconds(df["datetime"])
            if nonfitbit:
                devices["bpm"].update(df["device"][ok].str.strip())
            add("bpm", t0[ok], t0[ok], to_numbers(df["heartrate"])[ok])
        for item in f["sleep"]:
            df = load(item[2], ("datetime", "stage_duration", "stage"))
            if df is None:
                continue
            t0, ok = to_seconds(df["datetime"])
            dur = to_numbers(df["stage_duration"])
            code = df["stage"].str.strip().str.strip('"').str.lower().map(SLEEP_LEVELS).to_numpy(np.float64)
            ok &= np.isfinite(dur) & (dur >= 0)
            add("sleep", t0[ok], t0[ok] + dur[ok].astype(np.int64), code[ok])

        # device as written in the csv: the steps file first, else the heart-rate file
        named = Counter({k: v for k, v in (devices["steps"] or devices["bpm"]).items() if k})
        if named:
            device = named.most_common(1)[0][0]
            platform = platform_of(device)
        elif f["phase"] == 1 or FITBIT in brands:
            platform = device = FITBIT                    # Fitbit files have no device column
        else:
            platform = device = UNKNOWN
        return recs, platform, device, notes
