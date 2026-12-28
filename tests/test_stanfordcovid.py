"""DatasetLoader on tiny synthetic Stanford COVID-19 Wearables layouts (Phase 1 zip, Phase 2 folder)."""

import os
import sys
import json
import zipfile
import datetime as dt

import numpy as np
import pytest

from mhealthdata import DatasetLoader
from mhealthdata.datasets import UnknownDatasetError, detect

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import parse_my_dataset  # noqa: E402

DAY = dt.date(2024, 3, 6)     # a Wednesday


def p1_steps(uid, rows):
    return '"user","datetime","steps"\n' + "".join(f'"{uid}","{t}",{v}\n' for t, v in rows)


def p1_hr(uid, rows):
    return '"user","datetime","heartrate"\n' + "".join(f'"{uid}","{t}",{v}\n' for t, v in rows)


PHASE1 = {
    # DST fall-back style duplicate at 01:30 is kept (5 + 7 steps in that local minute)
    "A000001_steps.csv": p1_steps("A000001", [("2024-03-06 01:29:00", 3), ("2024-03-06 01:30:00", 5),
                                              ("2024-03-06 01:30:00", 7), ("2024-03-06 12:00:00", 700)]),
    "A000001_hr.csv": p1_hr("A000001", [("2024-03-06 08:00:05", 70), ("2024-03-06 08:00:10", 80)]),
    "A000001_sleep.csv": ('"user","datetime","stage_duration","stage"\n'
                          '"A000001","2024-03-06 23:00:00",600,"light"\n'
                          '"A000001","2024-03-06 23:10:00.000",300,"deep"\n'),
    # two parts of one person, overlapping with identical rows: merged, not double counted
    "AA0HAI1_1_steps.csv": p1_steps("AA0HAI1_1", [("2024-03-06 10:00:00", 10), ("2024-03-06 10:01:00", 20)]),
    "AA0HAI1_2_steps.csv": p1_steps("AA0HAI1_2", [("2024-03-06 10:01:00", 20), ("2024-03-06 10:02:00", 30)]),
    # the longterm file holds every row of the regular file and an earlier day
    "A000002_steps.csv": p1_steps("A000002", [("2024-03-06 09:00:00", 4)]),
    "A000002_steps_longterm.csv": p1_steps("A000002", [("2024-02-28 09:00:00", 9), ("2024-03-06 09:00:00", 4)]),
    "A000002_hr.csv": p1_hr("A000002", [("2024-03-06 09:00:00", 60)]),
}

ST = "device,start_datetime,end_datetime,steps\n"
WATCH = ("HK Apple Watch,2024-05-06 10:00:00,2024-05-06 10:02:00,40\n"
         "HK Apple Watch,2024-05-06 11:00:00,2024-05-06 10:59:00,99\n")        # negative interval: dropped
PHASE2 = {
    "P000001/Orig_Fitbit_ST.csv": "\ndatetime,steps\n2024-05-06 10:00:00,30\n",
    "P000001/Orig_Fitbit_HR.csv": "\ndatetime,heartrate\n2024-05-06 10:00:05,61\n",
    # whole track written twice after a blank line and a repeated header: the second copy is cut
    "P000002/Orig_NonFitbit_ST.csv": "\n" + ST + WATCH + "\n" + ST + WATCH,
    "P000002/Orig_NonFitbit_HR.csv": "\ndevice,datetime,heartrate\nHK Apple Watch,2024-05-06 10:00:30,90\n",
    # error text instead of steps; heart rate in 12-hour time from Google Fit
    "P000003/Orig_NonFitbit_ST.csv": "\nBigQuery error in query operation: Error processing job\n",
    "P000003/Orig_NonFitbit_HR.csv": "\ndevice,datetime,heartrate\nGF-GoogleFit,2024-05-06 1:00:00 PM,72\n",
    "P000004/Orig_NonFitbit_ST.csv": "\n" + ST + "SensOmics,2024-05-06 08:00:00,2024-05-06 08:00:30,12\n",
    "P000004/Orig_NonFitbit_HR.csv": "\ndevice,datetime,heartrate\n",
    "P000005/Orig_Fitbit_ST.csv": "\ndatetime,steps\n2024-05-06 10:00:00,5\n",
    "P000005/Orig_Fitbit_HR.csv": "\ndatetime,heartrate\n2024-05-06 10:00:05,60\n",
}


def write_files(root, files):
    for name, text in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "SNYDER"
    r.mkdir()
    with zipfile.ZipFile(r / "COVID-19-Wearables.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for name, text in PHASE1.items():
            zf.writestr(f"COVID-19-Wearables/{name}", text)
        zf.writestr("__MACOSX/COVID-19-Wearables/._A000001_steps.csv", "junk")
    # an unpacked Phase 1 folder with an extra participant: the zip must win, so A999999 is not read
    write_files(r / "COVID-19-Phase1-Wearables", {**PHASE1, "A999999_steps.csv": p1_steps("A999999", [("2024-03-06 10:00:00", 1)])})
    write_files(r / "COVID-19-Phase2-Wearables", PHASE2)
    (r / "COVID-19-Phase2-Wearables" / "P000001" / "._Orig_Fitbit_ST.csv").write_text("junk")
    (r / "COVID-19-Phase1-userdata.csv").write_text(('"id";"type";"datetime"\n"A000001";"COVID-19";06.12.2023 0:00\n'
                                                    '"AA0HAI1_1";"Non-COVID-19";04.08.2029 0:00\n'
                                                    '"AA0HAI1_2";"Non-COVID-19";09.09.2029 0:00\n'))
    (r / "COVID-19-Phase2-userdata.csv").write_text("ID,Covid-19TestDate,SymptomOnset,Status,Device\n"
                                                    "P000002,2024-05-10,-,prospective,AppleWatch\n"
                                                    "P000005,2024-05-10,2024-05-07,prospective,Fitbit\n")
    import pandas as pd
    with pd.ExcelWriter(r / "media-1.xlsx") as w:
        pd.DataFrame({"id": ["A000002"], "type": ["Healthy"], "datetime": ["2024-03-01 00:00:00"]}).to_excel(
            w, sheet_name="SuppTab1_symptom_dates", index=False)
    with pd.ExcelWriter(r / "41551_2020_640_MOESM3_ESM.xlsx") as w:
        t3 = [["Supplementary Table 3: COVID-19 Diagnoses"], ["Dates have been shifted to obscure PHI"], [],
              ["ParticipantID", "Category", "Symptom_dates", "covid_diagnosis_dates", "recovery_dates"],
              ["A000001", "COVID-19", "[Timestamp('2023-12-04 00:00:00')]", "[NaT]",
               "[Timestamp('2023-12-20 00:00:00'), Timestamp('2023-12-14 00:00:00')]"]]
        pd.DataFrame([row + [""] * (5 - len(row)) for row in t3]).to_excel(w, sheet_name="SuppTable3_Fig2a_COVID-19", index=False, header=False)
        t4 = [["Supplementary Table 4"], [], [], [], ["ParticipantID", "shift_sick_start", "shift_sick_end"],
              ["AA0HAI1_Illness_1", "2029-08-01 00:00:00", "2029-08-10 00:00:00"]]
        pd.DataFrame([row + [""] * (3 - len(row)) for row in t4]).to_excel(w, sheet_name="SuppTable4_Fig2a_Illnesses", index=False, header=False)
        pd.DataFrame([["no labels here"]]).to_excel(w, sheet_name="SuppTable1_Demogr_FullCohort", index=False)
    with pd.ExcelWriter(r / "41591_2021_1593_MOESM3_ESM.xlsx") as w:
        pd.DataFrame({"Participant ID": ["P000001"], "COVID-19 Test Date": ["2024-05-09"],
                      "COVID-19 Symptom Onset": ["-"], "Retrospective / Prospective": ["prospective"],
                      "Device": ["Fitbit"]}).to_excel(w, sheet_name="SourceData_COVID19_Positives", index=False)
    (r / "data_summary.py").write_text("print('not copied')\n")
    return r


def at(data, day, hh, mm, key):
    i = int(np.flatnonzero(data["idate"] == day.toordinal())[0])
    return int(data[key][i, hh * 60 + mm])


def test_detect_and_samples(root, tmp_path):
    assert detect(root) == "stanfordcovid"
    assert detect(root / "COVID-19-Wearables.zip") == "stanfordcovid"
    assert detect(root / "COVID-19-Phase2-Wearables") == "stanfordcovid"
    with DatasetLoader(root) as ds:
        assert ds.key == "stanfordcovid"
        assert ds.samples == ["A000001", "A000002", "AA0HAI1", "P000001", "P000002", "P000003", "P000004", "P000005"]
        assert ds.dataset.phase_source[1][0].is_zip                  # zip wins over the unpacked folder


def test_unknown_input_warns_and_raises(tmp_path, capsys):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "notes.csv").write_text("a,b\n1,2\n")
    with pytest.warns(UserWarning, match="unrecognized dataset"):
        with pytest.raises(UnknownDatasetError):
            DatasetLoader(tmp_path / "x")
    assert detect(tmp_path / "x") is None
    with pytest.raises(SystemExit) as e, pytest.warns(UserWarning):
        parse_my_dataset.main(["-i", str(tmp_path / "x"), "-o", str(tmp_path / "o"), "-q"])
    assert e.value.code == 1 and "unrecognized dataset" in capsys.readouterr().err


def test_save_layout_and_rules(root, tmp_path):
    out = tmp_path / "out"
    run = parse_my_dataset.main(["-i", str(root), "-o", str(out), "-q"])
    files = sorted(os.listdir(out / "dailynpz"))
    assert files == [f"{s}.npz" for s in ("A000001", "A000002", "AA0HAI1", "P000001", "P000002", "P000003", "P000004", "P000005")]
    assert sorted(run["copied"]) == ["COVID-19-Phase1-userdata.csv", "COVID-19-Phase2-userdata.csv"]  # no xlsx, .py
    assert sorted(set(os.listdir(out)) - {"dailynpz"}) == sorted(run["copied"] + ["parse_log.md", "userdata.csv"])
    assert run["status"] == {"ok": 7, "no_steps": 1}

    for f in files:
        d = np.load(out / "dailynpz" / f)
        assert d.files[0] == "idate" and d.files[-1] == "metadata" and "steps" in d.files
        assert len(d["idate"]) % 7 == 0
        assert dt.date.fromordinal(int(d["idate"][0])).weekday() == 0           # Monday ... Sunday
        assert dt.date.fromordinal(int(d["idate"][-1])).weekday() == 6
        assert set(json.loads(str(d["metadata"]))) == {"platform", "device"}    # no clock labels
        assert "tz" not in d.files

    a = np.load(out / "dailynpz" / "A000001.npz")
    assert at(a, DAY, 1, 30, "steps") == 12                     # duplicate timestamp kept and summed
    assert at(a, DAY, 12, 0, "steps") == 255                    # uint8 clip
    assert at(a, DAY, 8, 0, "bpm") == 75                        # 5-s points averaged per minute
    assert at(a, DAY, 23, 5, "sleep") == 5 and at(a, DAY, 23, 12, "sleep") == 7     # light, deep (.fff time)
    assert json.loads(str(a["metadata"])) == {"platform": "Fitbit", "device": "Fitbit"}

    m = np.load(out / "dailynpz" / "AA0HAI1.npz")
    assert int(m["steps"].sum()) == 60                         # 10 + 20 + 30: the overlap is not counted twice
    lt = np.load(out / "dailynpz" / "A000002.npz")
    assert int(lt["steps"].sum()) == 13 and at(lt, dt.date(2024, 2, 28), 9, 0, "steps") == 9   # longterm used

    w = np.load(out / "dailynpz" / "P000002.npz")
    assert int(w["steps"].sum()) == 40                          # second copy cut, negative interval dropped
    assert json.loads(str(w["metadata"])) == {"platform": "AppleHealth", "device": "HK Apple Watch"}
    assert at(w, dt.date(2024, 5, 6), 10, 0, "bpm") == 90
    row = {r["sample"]: r for r in run["samples"]}
    assert row["P000002"]["notes"] == {"second copy of the track cut off": 1, "negative step intervals dropped": 1}

    g = np.load(out / "dailynpz" / "P000003.npz")
    assert int(g["steps"].sum()) == 0 and g["steps"].shape == g["bpm"].shape   # zeros imputed
    assert at(g, dt.date(2024, 5, 6), 13, 0, "bpm") == 72                         # 1:00:00 PM
    assert json.loads(str(g["metadata"])) == {"platform": "GoogleHealth", "device": "GF-GoogleFit"}
    assert row["P000003"]["status"] == "no_steps"

    s = np.load(out / "dailynpz" / "P000004.npz")
    assert json.loads(str(s["metadata"])) == {"platform": "N/A", "device": "SensOmics"}
    assert "bpm" not in s.files                                 # header-only heart-rate file
    f = np.load(out / "dailynpz" / "P000001.npz")
    assert json.loads(str(f["metadata"])) == {"platform": "Fitbit", "device": "Fitbit"}


def test_sample_npz_uint16_weight_matches_steps():
    from mhealthdata.datasets.base import Records, sample_npz
    t = np.datetime64("2024-03-06T08:00:00").astype("datetime64[s]").astype(np.int64)

    def pack(dtype):
        steps, weight = Records(), Records()
        steps.add([t], [t + 60], [700])
        weight.add([t], [t], [300.4])
        return sample_npz({"steps": steps, "weight": weight}, "Fitbit", "Scale", dtype)[0]

    d8, d16 = pack("uint8"), pack("uint16")
    assert d8["steps"].dtype == np.uint8 and d16["steps"].dtype == np.uint16
    assert d8["weight"].dtype == d8["steps"].dtype and d16["weight"].dtype == d16["steps"].dtype
    i = int(np.flatnonzero(d16["steps"].sum(axis=1) > 0)[0])
    assert d8["steps"].max() == 255 and d16["steps"].max() == 700
    assert d8["weight"][i] == 255 and d16["weight"][i] == 300
    assert int((d16["weight"] != 0).sum()) == 1


def test_uint16_and_zip_input(root, tmp_path):
    with DatasetLoader(root / "COVID-19-Wearables.zip") as ds:
        assert ds.samples == ["A000001", "A000002", "AA0HAI1"]
        d16 = ds.get_sample_data("A000001", dtype="uint16")
        d8 = ds.get_sample_data("A000001")
        run = ds.save(tmp_path / "z", samples=["A000002"])
    assert d16["steps"].dtype == np.uint16 and d16["bpm"].dtype == np.uint16 and d16["sleep"].dtype == np.uint8
    assert at(d16, DAY, 12, 0, "steps") == 700 and at(d8, DAY, 12, 0, "steps") == 255
    assert run["copied"] == [] and os.listdir(tmp_path / "z" / "dailynpz") == ["A000002.npz"]


def test_userdata_and_log(root, tmp_path):
    import pandas as pd
    out = tmp_path / "out"
    with DatasetLoader(root) as ds:
        run = ds.save(out)
    u = pd.read_csv(out / "userdata.csv", sep=";", dtype=str)
    assert list(u.columns) == ["UID", "Phase", "Device", "Ndays", "Nsteps", "Nsleep", "Nbpm", "Labels"]
    u = u.set_index("UID")
    assert len(u) == 8
    a = u.loc["A000001"]
    assert (a.Phase, a.Device, int(a.Nsteps), int(a.Nsleep), int(a.Nbpm)) == ("Phase-1", "Fitbit", 1, 1, 1)
    assert int(a.Ndays) == len(np.load(out / "dailynpz" / "A000001.npz")["idate"]) == 7
    assert json.loads(a.Labels) == {"Symptom_dates": "2023-12-04", "COVID-19": "2023-12-06",
                                    "recovery_dates": ["2023-12-14", "2023-12-20"]}       # csv + xlsx, by date
    assert json.loads(u.loc["A000002", "Labels"]) == {"Healthy": "2024-03-01"}            # media-1.xlsx
    assert list(json.loads(u.loc["AA0HAI1", "Labels"])) == ["shift_sick_start", "Non-COVID-19", "shift_sick_end"]
    assert list(json.loads(u.loc["P000005", "Labels"])) == ["SymptomOnset", "Covid-19TestDate"]   # by date
    assert u.loc["P000002", "Device"] == "Apple Watch" and u.loc["P000003", "Device"] == "GoogleFit"   # no platform
    assert json.loads(u.loc["P000002", "Labels"]) == {"Covid-19TestDate": "2024-05-10"}                 # '-' skipped
    assert json.loads(u.loc["AA0HAI1", "Labels"])["Non-COVID-19"] == ["2029-08-04", "2029-09-09"]   # parts merged
    assert json.loads(u.loc["P000004", "Labels"]) == {}
    assert json.loads(u.loc["P000001", "Labels"]) == {"COVID-19 Test Date": "2024-05-09"}     # Nature Med source data and int(u.loc["P000003", "Nsteps"]) == 0
    assert int(u.loc["A000002", "Nsteps"]) == 2                     # two days with steps (longterm file)
    log = (out / "parse_log.md").read_text()
    assert run["log"].endswith("parse_log.md")
    for text in ("# Stanford COVID-19 Wearables", "Mishra T.", "Alavi A.", "## Phase 1", "## Phase 2",
                 "COVID-19-Wearables.zip` (zip, 8 data files)", "Not read (same files; the zip is preferred)",
                 "| … with all-zero steps (heart rate or sleep only) | 1 |", "| samples with sleep data | 1 |",
                 "| … label `COVID-19` | 1 |", "| … label `Non-COVID-19` | 1 |", "| … label `Covid-19TestDate` | 2 |",
                 "were cut at the second copy", "| AppleHealth | HK Apple Watch | 1 |", "**Dates are de-identified.**",
                 "sheet `SuppTable3_Fig2a_COVID-19`", "the xlsx files themselves are not copied",
                 "2 `<ID>_<part>_steps.csv`", "1 `<ID>_steps_longterm.csv`", "`steps` (N, 1440) uint8"):
        assert text in log, text
    home = os.path.expanduser("~")
    if str(tmp_path).startswith(home):
        assert home not in log
