"""Walk-forward backtest: predict each block of matches from earlier matches only, then judge it
against the closing odds, the best public estimate of the true probabilities.

The one number that matters is whether the model's log loss beats the market's. A model that is
worse than the closing price cannot make money in the long run, whatever one lucky stretch of bets
looks like.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from iddia import model
from iddia.market import devig, kelly_stake


def walk_forward(matches: pd.DataFrame, start: str | pd.Timestamp, refit_days: int = 14, min_train: int = 200,
                 **fit_kwargs) -> pd.DataFrame:
    """The matches from `start` on with the model's probabilities, each from a fit on earlier dates only.

    Matches with a team the fit has never seen (promoted sides) are left out.
    """
    df = matches.sort_values("date", kind="stable").reset_index(drop=True)
    end, block, rows = df["date"].max() + pd.Timedelta(days=1), pd.Timestamp(start), []
    while block < end:
        following = block + pd.Timedelta(days=refit_days)
        test = df[(df["date"] >= block) & (df["date"] < following)]
        train = df[df["date"] < block]
        if len(test) and len(train) >= min_train:
            fitted = model.fit(train, block, **fit_kwargs)
            known = test[test["home"].isin(fitted.teams) & test["away"].isin(fitted.teams)]
            rows += [{"row": r.Index, **fitted.predict(r.home, r.away)} for r in known.itertuples()]
        block = following
    if not rows:
        raise ValueError("no match could be predicted: start too early, too few earlier matches, or unknown teams only")
    return df.join(pd.DataFrame(rows).set_index("row"), how="inner")


def _log_loss(p: np.ndarray, outcome: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(p)), outcome], 1e-12, None)).mean())


def _candidates(preds: pd.DataFrame, market: str, p_cols: list[str], o_cols: list[str], c_cols: list[str],
                wins: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Per match the outcome with the best expected value at the open price, with its closing fair chance."""
    p, o = preds[p_cols].to_numpy(float), preds[o_cols].to_numpy(float)
    fair = devig(preds[c_cols].to_numpy(float))
    ev = np.where(np.isnan(o), -np.inf, p * o - 1)
    best = ev.argmax(axis=1)
    rows = np.arange(len(preds))
    return pd.DataFrame({"date": preds["date"].to_numpy(), "market": market, "pick": np.array(names)[best],
                         "p": p[rows, best], "odds": o[rows, best], "ev": ev[rows, best],
                         "clv": o[rows, best] * fair[rows, best] - 1, "won": wins[rows, best]})


def evaluate(preds: pd.DataFrame, min_edge: float = 0.05, stake_fraction: float = 0.25, stake_cap: float = 0.05,
             seed: int = 0, resamples: int = 2000) -> dict:
    """Score walk_forward's output: probability quality against the market, then a simulated betting record.

    A bet is placed on the best outcome of each market when its expected value at the open price is
    at least min_edge. clv is the closing line value: odds taken times the closing fair chance, minus 1.
    A positive average means the price we took was better than where the market ended up.
    """
    p = preds.dropna(subset=["c_h", "c_d", "c_a"])
    outcome = np.select([p["hg"] > p["ag"], p["hg"] == p["ag"]], [0, 1], 2)
    model_p, market_p = p[["p_h", "p_d", "p_a"]].to_numpy(float), devig(p[["c_h", "c_d", "c_a"]].to_numpy(float))
    result = {"matches": len(p), "logloss_model": _log_loss(model_p, outcome),
              "logloss_market": _log_loss(market_p, outcome),
              "logloss_uniform": float(np.log(3))}

    one_hot = np.eye(3, dtype=bool)[outcome]
    candidates = [_candidates(p, "1X2", ["p_h", "p_d", "p_a"], ["o_h", "o_d", "o_a"], ["c_h", "c_d", "c_a"],
                              one_hot, ["home", "draw", "away"])]
    ou = p.dropna(subset=["o_over", "o_under", "c_over", "c_under"])
    if len(ou):
        over = (ou["hg"] + ou["ag"] > 2.5).to_numpy()
        candidates.append(_candidates(ou, "O/U 2.5", ["p_over", "p_under"], ["o_over", "o_under"],
                                      ["c_over", "c_under"], np.c_[over, ~over], ["over", "under"]))
    bets = pd.concat(candidates, ignore_index=True)
    bets = bets[bets["ev"] >= min_edge].sort_values("date", kind="stable").reset_index(drop=True)

    profit = (bets["won"] * bets["odds"] - 1).to_numpy(float)
    result |= {"bets": len(bets), "hit_rate": float(bets["won"].mean()) if len(bets) else np.nan,
               "roi": float(profit.mean()) if len(bets) else np.nan,
               "avg_clv": float(bets["clv"].mean()) if len(bets) else np.nan}
    if len(bets):
        rng = np.random.default_rng(seed)
        draws = rng.choice(profit, (resamples, len(profit))).mean(axis=1)
        result["roi_95"] = tuple(float(v) for v in np.percentile(draws, [2.5, 97.5]))
        bankroll, peak, worst = 1.0, 1.0, 0.0
        for _, day in bets.groupby("date", sort=True):
            start = bankroll
            for b in day.itertuples():
                bankroll += start * kelly_stake(b.p, b.odds, stake_fraction, stake_cap) * (b.won * b.odds - 1)
            peak = max(peak, bankroll)
            worst = max(worst, 1 - bankroll / peak)
        result |= {"bankroll_end": bankroll, "max_drawdown": worst}
    return result


def report(result: dict) -> str:
    """The evaluation as plain text, with the verdict first."""
    better = result["logloss_model"] < result["logloss_market"]
    lines = [f"matches judged: {result['matches']}",
             f"log loss  model {result['logloss_model']:.4f}  market {result['logloss_market']:.4f}  "
             f"(guessing evenly {result['logloss_uniform']:.4f}; lower is better)",
             "verdict: " + ("the model beats the closing price on these matches; check it holds on more data"
                            if better else "the model does NOT beat the closing price: no basis for betting on it")]
    if result["bets"]:
        low, high = result["roi_95"]
        lines += [f"bets {result['bets']}, hit rate {result['hit_rate']:.1%}, ROI {result['roi']:+.1%} "
                  f"(95% range {low:+.1%} to {high:+.1%}), average closing line value {result['avg_clv']:+.1%}",
                  f"quarter-Kelly bankroll: 1.00 -> {result['bankroll_end']:.2f}, worst drawdown {result['max_drawdown']:.0%}"]
    else:
        lines.append("no bets met the edge threshold")
    return "\n".join(lines)
