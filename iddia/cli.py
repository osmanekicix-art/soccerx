"""Command line: fetch the data, backtest the model against the market, price upcoming matches.

    python -m iddia fetch --leagues T1 E0
    python -m iddia backtest --league T1
    python -m iddia predict --league T1
    python -m iddia predict --league T1 --home Galatasaray --away Fenerbahce --odds 2.1 3.4 3.5
"""
from __future__ import annotations

import argparse
import difflib
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from iddia import backtest, data, model
from iddia.market import devig, kelly_stake

CACHE = Path("data")
WARNING = ("Bir model piyasayı yenmedikçe (backtest'te log loss ve kapanış oranı farkı) bahis gerekçesi sayılmaz. "
           "Aşağıdakiler olasılık tahminidir, kazanç garantisi değil.")


def seasons_arg(args: argparse.Namespace) -> list[int]:
    """Season start years: the last `--seasons` seasons up to the running one."""
    last = data.current_season(date.today())
    return list(range(last - args.seasons + 1, last + 1))


def history(args: argparse.Namespace) -> pd.DataFrame:
    """Download what is missing and load the league's results."""
    paths = data.fetch([args.league], seasons_arg(args), CACHE)
    df = data.load(paths, args.league)
    if df.empty:
        raise SystemExit(f"no results found for {args.league}")
    return df


def best_picks(p: dict[str, float], odds: dict[str, float], fair: dict[str, float], min_edge: float,
               fraction: float, cap: float) -> list[dict]:
    """For each market, the outcome with the best expected value at the given odds."""
    markets = {"1X2": [("home", "p_h", "h"), ("draw", "p_d", "d"), ("away", "p_a", "a")],
               "O/U 2.5": [("over", "p_over", "over"), ("under", "p_under", "under")]}
    out = []
    for market, outcomes in markets.items():
        scored = [(p[pc] * odds[k] - 1, name, pc, k) for name, pc, k in outcomes if np.isfinite(odds.get(k, np.nan))]
        if not scored:
            continue
        ev, name, pc, k = max(scored)
        out.append({"market": market, "pick": name, "model": p[pc], "market_fair": fair.get(k, np.nan),
                    "odds": odds[k], "ev": ev, "stake": kelly_stake(p[pc], odds[k], fraction, cap),
                    "bet": ev >= min_edge})
    return out


def cmd_fetch(args: argparse.Namespace) -> None:
    paths = data.fetch(args.leagues, seasons_arg(args), CACHE)
    print(f"{len(paths)} files in {CACHE}/")


def cmd_backtest(args: argparse.Namespace) -> None:
    df = history(args)
    half = (df["date"].max() - df["date"].min()) / 2
    start = pd.Timestamp(args.start) if args.start else (df["date"].min() + half).normalize()
    preds = backtest.walk_forward(df, start, args.refit_days, half_life_days=args.half_life)
    print(f"{data.LEAGUES.get(args.league, args.league)}: {len(df)} matches, judged from {start.date()}\n")
    print(backtest.report(backtest.evaluate(preds, args.min_edge, args.kelly, args.cap)))


def cmd_predict(args: argparse.Namespace) -> None:
    df = history(args)
    fitted = model.fit(df, pd.Timestamp.today().normalize() + pd.Timedelta(days=1), half_life_days=args.half_life)
    print(WARNING + "\n")
    if args.home:
        rows = pd.DataFrame([{"home": args.home, "away": args.away, "date": pd.Timestamp.today().normalize(),
                              **dict(zip(("o_h", "o_d", "o_a"), args.odds or [np.nan] * 3))}])
    else:
        fixtures = data.normalise(data.read_raw(data.fetch_fixtures(CACHE)))
        rows = fixtures[(fixtures["league"] == args.league) & (fixtures["date"] >= pd.Timestamp.today().normalize())]
    table = []
    for r in rows.itertuples():
        for team in (r.home, r.away):
            if not fitted.knows(team):
                close = difflib.get_close_matches(team, fitted.teams, n=1)
                print(f"skipped {r.home} - {r.away}: unknown team {team!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
                break
        else:
            p = fitted.predict(r.home, r.away)
            odds = {k: getattr(r, f"o_{k}", np.nan) for k in ("h", "d", "a", "over", "under")}
            fair = {}
            if np.isfinite([odds["h"], odds["d"], odds["a"]]).all():
                fair = dict(zip(("h", "d", "a"), devig(np.array([odds["h"], odds["d"], odds["a"]]))))
            if np.isfinite([odds["over"], odds["under"]]).all():
                fair |= dict(zip(("over", "under"), devig(np.array([odds["over"], odds["under"]]))))
            table.append(pd.DataFrame([{"date": r.date.date(), "match": f"{r.home} - {r.away}", **pick}
                                       for pick in best_picks(p, odds, fair, args.min_edge, args.kelly, args.cap)]))
    if not table:
        print("nothing to show")
        return
    out = pd.concat(table, ignore_index=True)
    if not args.all:
        out = out[out["bet"]]
    out = out.drop(columns="bet").assign(stake_pct=lambda d: 100 * d["stake"]).drop(columns="stake")
    print(out.round(3).to_string(index=False) if len(out) else f"no outcome has an expected value of {args.min_edge:+.0%} or more")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--seasons", type=int, default=5, help="how many seasons of history (default 5)")

    f = sub.add_parser("fetch", help="download results and odds")
    f.add_argument("--leagues", nargs="+", default=["T1"], choices=sorted(data.LEAGUES))
    common(f)
    f.set_defaults(run=cmd_fetch)

    def modelling(p: argparse.ArgumentParser) -> None:
        p.add_argument("--league", default="T1", choices=sorted(data.LEAGUES))
        p.add_argument("--min-edge", type=float, default=0.05, help="smallest expected value to bet (default 0.05)")
        p.add_argument("--kelly", type=float, default=0.25, help="fraction of the Kelly stake (default 0.25)")
        p.add_argument("--cap", type=float, default=0.05, help="largest stake as a share of bankroll (default 0.05)")
        p.add_argument("--half-life", type=float, default=365.0, help="days after which a match counts half")
        common(p)

    b = sub.add_parser("backtest", help="walk-forward test against the closing odds")
    modelling(b)
    b.add_argument("--start", help="first date judged, YYYY-MM-DD (default: halfway through the data)")
    b.add_argument("--refit-days", type=int, default=14)
    b.set_defaults(run=cmd_backtest)

    p = sub.add_parser("predict", help="price upcoming matches against the current odds")
    modelling(p)
    p.add_argument("--home", help="one match: home team, as football-data spells it")
    p.add_argument("--away")
    p.add_argument("--odds", type=float, nargs=3, metavar=("HOME", "DRAW", "AWAY"))
    p.add_argument("--all", action="store_true", help="show every match, not only those over the edge")
    p.set_defaults(run=cmd_predict)

    args = ap.parse_args()
    if args.command == "predict" and bool(args.home) != bool(args.away):
        ap.error("--home and --away go together")
    args.run(args)


if __name__ == "__main__":
    main()
