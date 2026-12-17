"""Tests of the betting model on made-up data: no network, nothing downloaded.

    python -m pytest
"""
import os
import time
from datetime import date

import numpy as np
import pandas as pd
import pytest

from iddia import backtest, data, model
from iddia.cli import best_picks
from iddia.market import devig, kelly_stake

SAMPLE = """Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,B365H,B365D,B365A,PSCH,PSCD,PSCA,B365>2.5,B365<2.5
T1,12/08/23,17:00,Alpha,Beta,2,1,H,2.10,3.40,3.60,2.00,3.50,3.80,1.90,1.95
T1,13/08/2023,19:00,Gamma,Delta,0,0,D,1.50,4.00,7.00,,,,1.60,2.30
"""


def simulate(seed: int = 0, teams: int = 16, seasons: int = 3, margin: float = 1.05) -> tuple[pd.DataFrame, dict]:
    """Seasons of double round robins from known strengths. The odds are the true chances plus a margin."""
    rng = np.random.default_rng(seed)
    attack, weak = rng.normal(0, .25, teams), rng.normal(0, .2, teams)
    attack, weak = attack - attack.mean(), weak - weak.mean()
    truth = {"mu": 0.2, "home": 0.25, "attack": attack, "weak": weak}
    rows = []
    for season in range(seasons):
        pairs = [(i, j) for i in range(teams) for j in range(teams) if i != j]
        rng.shuffle(pairs)
        for k, (i, j) in enumerate(pairs):
            lam = np.exp(truth["mu"] + truth["home"] + attack[i] + weak[j])
            nu = np.exp(truth["mu"] + attack[j] + weak[i])
            p = model.probabilities(model.score_matrix(lam, nu, 0.0))
            o = 1 / (np.array([p["p_h"], p["p_d"], p["p_a"]]) * margin)
            ou = 1 / (np.array([p["p_over"], p["p_under"]]) * margin)
            rows.append({"league": "X", "date": pd.Timestamp(2020 + season, 8, 15) + pd.Timedelta(days=int(k * 270 / len(pairs))),
                         "home": f"T{i}", "away": f"T{j}", "hg": rng.poisson(lam), "ag": rng.poisson(nu),
                         "o_h": o[0], "o_d": o[1], "o_a": o[2], "c_h": o[0], "c_d": o[1], "c_a": o[2],
                         "o_over": ou[0], "o_under": ou[1], "c_over": ou[0], "c_under": ou[1]})
    return pd.DataFrame(rows), truth


def test_score_matrix_is_a_distribution_and_plain_poisson_without_rho():
    m = model.score_matrix(1.6, 1.1, 0.0)
    assert m.sum() == pytest.approx(1)
    p = model.probabilities(m)
    assert p["p_h"] + p["p_d"] + p["p_a"] == pytest.approx(1) and p["p_over"] + p["p_under"] == pytest.approx(1)
    assert m[2, 1] / m[1, 1] == pytest.approx(1.6 / 2 * 1.0, rel=1e-6) and p["p_h"] > p["p_a"]
    tilted = model.score_matrix(1.6, 1.1, -0.1)
    assert tilted[0, 0] > m[0, 0] and tilted[1, 1] > m[1, 1]   # negative rho: more 0-0 and 1-1


def test_the_fit_recovers_known_strengths():
    matches, truth = simulate()
    fitted = model.fit(matches, matches["date"].max() + pd.Timedelta(days=1), half_life_days=1e6)
    order = [fitted.teams.index(f"T{i}") for i in range(len(truth["attack"]))]
    assert np.corrcoef(fitted.attack[order], truth["attack"])[0, 1] > 0.8
    assert np.corrcoef(fitted.weak[order], truth["weak"])[0, 1] > 0.7
    assert fitted.home == pytest.approx(truth["home"], abs=0.15) and abs(fitted.rho) < 0.15


def test_the_fit_refuses_too_little_history():
    matches, _ = simulate(teams=4, seasons=1)
    with pytest.raises(ValueError):
        model.fit(matches, matches["date"].min() + pd.Timedelta(days=5))


def test_devig_gives_probabilities_below_the_implied_ones():
    odds = np.array([2.0, 3.5, 4.0])
    for method in ("power", "proportional"):
        fair = devig(odds, method)
        assert fair.sum() == pytest.approx(1) and (fair < 1 / odds).all() and np.argsort(fair).tolist() == [2, 1, 0]
    table = devig(np.array([[2.0, 3.5, 4.0], [np.nan, 3.0, 3.0]]))
    assert table.shape == (2, 3) and np.isnan(table[1]).all() and table[0].sum() == pytest.approx(1)


def test_kelly_stake():
    assert kelly_stake(.5, 2.2, fraction=1, cap=1) == pytest.approx(0.1 / 1.2)
    assert kelly_stake(.5, 2.2, fraction=.25, cap=1) == pytest.approx(0.1 / 1.2 / 4)
    assert kelly_stake(.5, 2.2, fraction=1, cap=.01) == 0.01
    assert kelly_stake(.4, 2.2) == 0 and kelly_stake(.9, 1.0) == 0 and kelly_stake(np.nan, 2.0) == 0


def test_normalise_reads_football_data_columns(tmp_path):
    path = tmp_path / "T1.csv"
    path.write_text(SAMPLE, encoding="utf-8")
    df = data.normalise(data.read_raw(path))
    assert df["date"].dt.strftime("%Y-%m-%d").tolist() == ["2023-08-12", "2023-08-13"]
    assert df.loc[0, ["o_h", "c_h"]].tolist() == [2.10, 2.00]    # open from Bet365, close from Pinnacle
    assert df.loc[1, ["o_h", "c_h"]].tolist() == [1.50, 1.50]    # no closing price: falls back to the open one
    assert df.loc[1, ["o_over", "c_under"]].tolist() == [1.60, 2.30] and df[["hg", "ag"]].sum().sum() == 3


def test_fetch_downloads_finished_seasons_once_and_refreshes_the_running_one(tmp_path):
    calls = []

    def fake(url, path):
        calls.append(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(SAMPLE, encoding="utf-8")

    today = date(2024, 1, 15)   # season 2023 is running
    paths = data.fetch(["T1"], [2022, 2023], tmp_path, today, fake)
    assert len(calls) == 2 and calls[0].endswith("/mmz4281/2223/T1.csv") and all(p.exists() for p in paths)
    data.fetch(["T1"], [2022, 2023], tmp_path, today, fake)
    assert len(calls) == 2
    old = time.time() - 3 * 86400
    for p in paths:
        os.utime(p, (old, old))
    data.fetch(["T1"], [2022, 2023], tmp_path, today, fake)
    assert len(calls) == 3 and calls[-1].endswith("/mmz4281/2324/T1.csv")


def test_fetch_keeps_an_old_copy_when_the_refresh_fails_and_stops_when_there_is_none(tmp_path):
    def broken(url, path):
        raise OSError("offline")

    with pytest.raises(RuntimeError, match="by hand") as stopped:
        data.fetch(["T1"], [2023], tmp_path, date(2024, 1, 15), broken)
    assert "https://football-data.co.uk/mmz4281/2324/T1.csv" in str(stopped.value)
    path = tmp_path / "2324" / "T1.csv"
    path.parent.mkdir(parents=True)
    path.write_text(SAMPLE, encoding="utf-8")
    os.utime(path, (time.time() - 5 * 86400,) * 2)
    assert data.fetch(["T1"], [2023], tmp_path, date(2024, 1, 15), broken) == [path]


def test_walk_forward_never_sees_the_future(monkeypatch):
    matches, _ = simulate(teams=12)
    start, calls, real = pd.Timestamp(2022, 8, 1), [], model.fit

    def spy(train, ref, **kwargs):
        calls.append((train["date"].max(), pd.Timestamp(ref)))
        return real(train, ref, **kwargs)

    monkeypatch.setattr(model, "fit", spy)
    preds = backtest.walk_forward(matches, start, refit_days=28)
    assert calls and all(last < ref for last, ref in calls) and preds["date"].min() >= start

    early = preds[preds["date"] < start + pd.Timedelta(days=56)]
    scrambled = matches.assign(hg=np.where(matches["date"] >= start + pd.Timedelta(days=60), 9, matches["hg"]))
    again = backtest.walk_forward(scrambled, start, refit_days=28)
    same = again.loc[early.index, ["p_h", "p_d", "p_a"]].to_numpy()
    assert np.allclose(same, early[["p_h", "p_d", "p_a"]].to_numpy())   # changing later results moves nothing


def test_against_honest_odds_the_model_does_not_beat_the_market():
    matches, _ = simulate(teams=12)
    result = backtest.evaluate(backtest.walk_forward(matches, "2022-08-01", refit_days=28))
    assert result["matches"] > 100 and result["logloss_model"] > result["logloss_market"]
    assert result["logloss_model"] < result["logloss_uniform"]   # but it does learn something
    assert "does NOT beat" in backtest.report(result)


def test_evaluate_counts_bets_roi_clv_and_the_bankroll_by_hand():
    preds = pd.DataFrame({
        "date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03"]), "hg": [2, 0, 3], "ag": [0, 1, 1],
        "p_h": .6, "p_d": .2, "p_a": .2, "p_over": .5, "p_under": .5,
        "o_h": 2.0, "o_d": 3.0, "o_a": 3.0, "c_h": 2.0, "c_d": 3.0, "c_a": 3.0,
        "o_over": 1.8, "o_under": 1.8, "c_over": 1.8, "c_under": 1.8})
    result = backtest.evaluate(preds, min_edge=0.05)
    assert result["bets"] == 3 and result["hit_rate"] == pytest.approx(2 / 3)
    assert result["roi"] == pytest.approx(1 / 3)
    assert result["avg_clv"] == pytest.approx(2.0 * devig(np.array([2.0, 3.0, 3.0]))[0] - 1)
    assert result["bankroll_end"] == pytest.approx(1.05 * 0.95 * 1.05)   # a 5 % stake each day: win, lose, win
    assert result["max_drawdown"] == pytest.approx(0.05)
    assert backtest.evaluate(preds, min_edge=0.5)["bets"] == 0


def test_best_picks_chooses_the_best_outcome_per_market_and_respects_the_threshold():
    p = {"p_h": .5, "p_d": .3, "p_a": .2, "p_over": .6, "p_under": .4}
    odds = {"h": 2.2, "d": 3.2, "a": 5.0, "over": 1.7, "under": 2.3}
    picks = {x["market"]: x for x in best_picks(p, odds, {}, min_edge=0.05, fraction=.25, cap=.05)}
    assert picks["1X2"]["pick"] == "home" and picks["1X2"]["ev"] == pytest.approx(.1) and picks["1X2"]["bet"]
    assert picks["O/U 2.5"]["pick"] == "over" and picks["O/U 2.5"]["ev"] == pytest.approx(.02)
    assert not picks["O/U 2.5"]["bet"] and picks["O/U 2.5"]["stake"] > 0
