"""The real football-data files in data/: read completely, and the model runs on them. Skipped without the files.

    python -m pytest
"""
from pathlib import Path

import numpy as np
import pytest

from iddia import backtest, data

FILES = sorted(Path("data").glob("*/T1.csv"))
pytestmark = pytest.mark.skipif(len(FILES) < 3, reason="no Süper Lig files in data/")


def test_the_real_files_are_read_completely():
    df = data.load(FILES, "T1")
    assert len(df) > 1000 and df["date"].is_monotonic_increasing
    assert df[["hg", "ag"]].notna().all().all() and df["home"].nunique() >= 18
    assert df["c_h"].notna().mean() > 0.95 and df["o_over"].notna().mean() > 0.9
    assert df[["o_h", "o_d", "o_a", "c_h", "c_d", "c_a"]].min().min() > 1
    margin = (1 / df[["c_h", "c_d", "c_a"]]).sum(axis=1)
    assert 1.0 < margin.median() < 1.15   # a bookmaker's margin, not a parsing slip


def test_a_walk_forward_on_the_real_matches_runs_and_learns_something():
    df = data.load(FILES, "T1")
    preds = backtest.walk_forward(df, df["date"].max() - np.timedelta64(365, "D"), refit_days=60)
    result = backtest.evaluate(preds)
    assert result["matches"] > 150 and result["logloss_model"] < result["logloss_uniform"]
    assert "verdict" in backtest.report(result)
