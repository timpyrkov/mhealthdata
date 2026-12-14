"""scripts/find_my_cadence.py: walking cadence detection and the --impute-walk / --impute-run fallbacks."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import find_my_cadence as fc  # noqa: E402


def _steps(walk_minutes, cadence=110, seed=0):
    """(60, 1440) step counts: light activity everywhere, plus walk_minutes at cadence +- 2."""
    rng = np.random.default_rng(seed)
    x = rng.geometric(0.08, (60, 1440)) * (rng.random((60, 1440)) < 0.3)
    flat = x.reshape(-1)
    idx = rng.choice(flat.size, walk_minutes, replace=False)
    flat[idx] = cadence + rng.integers(-2, 3, walk_minutes)
    return np.clip(x, 0, 255).astype(np.uint8)


def test_walk_reference():
    female, male = (fc.WALK_IMPUTE_SEX[s][0] for s in ("female", "male"))
    assert fc.walk_reference() == fc.WALK_IMPUTE_MEAN                                # nothing known
    assert fc.walk_reference(None, 190) == fc.WALK_IMPUTE_MEAN                       # height alone is not used
    assert fc.walk_reference("female") == female and fc.walk_reference("M") == male  # sex only
    assert fc.walk_reference("female", 174.5) == pytest.approx(female - 2.72)       # 10 cm taller: slower
    assert fc.walk_reference("male", 300) == male                                    # implausible height ignored
    assert fc.normalize_sex("Woman") == "female" and fc.normalize_sex(np.nan) is None


def test_imputation_flags():
    found = fc.find_my_cadence(_steps(3000), impute_walk=True, sex="male", height=190)
    assert abs(found["Walking"] - 110) <= 3 and found["WalkImputed"] == 0
    plain = fc.find_my_cadence(_steps(0))
    assert plain["Walking"] is None and "WalkImputed" not in plain                   # only with the option
    r = fc.find_my_cadence(_steps(0), impute_walk=True, sex="female", height=164.5)  # also imputes running
    assert r["Walking"] == round(fc.WALK_IMPUTE_SEX["female"][0]) and r["WalkImputed"] == 1
    assert r["Running"] == round(fc.RUN_IMPUTE_RATIO * r["Walking"]) and r["RunImputed"] == 1
    run_only = fc.find_my_cadence(_steps(0), impute_run=True)                        # no walking: nothing to scale
    assert run_only["Walking"] is None and run_only["Running"] is None and run_only["RunImputed"] is None


def test_cli_columns(tmp_path, monkeypatch, capsys):
    for name, walk in (("a", 3000), ("b", 0)):
        np.savez(tmp_path / f"{name}.npz", steps=_steps(walk))
    users = tmp_path / "users.csv"
    users.write_text("UID;sex;height_cm\nb;female;\n")
    out = tmp_path / "cadence.csv"
    monkeypatch.setattr(sys, "argv", ["x", "-i", str(tmp_path), "-o", str(out), "--impute-walk",
                                      "--userdata", str(users), "-j", "1"])
    fc.main()
    df = pd.read_csv(out).set_index("UID")
    assert list(df.columns[:4]) == ["Walking", "Running", "WalkImputed", "RunImputed"]
    assert df.loc["a", "WalkImputed"] == 0 and df.loc["b", "WalkImputed"] == 1
    assert df.loc["b", "Walking"] == round(fc.WALK_IMPUTE_SEX["female"][0]) and df.loc["b", "RunImputed"] == 1
    assert "imputed 1" in capsys.readouterr().out
