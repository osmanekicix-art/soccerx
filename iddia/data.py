"""football-data.co.uk: download, cache and normalise match results with bookmaker odds.

Each season file has one row per match: result, and odds from several bookmakers. For each match we
keep an "open" price (the last one taken before the closing price: Pinnacle, else Bet365, else the
market average) and a "close" price, in the same preference order. A row without a closing price
falls back to its open price.
"""
from __future__ import annotations

import time
import urllib.request
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

BASE = "https://football-data.co.uk"   # the www. address only redirects here
LEAGUES = {"T1": "Süper Lig", "E0": "Premier League", "E1": "Championship", "SP1": "La Liga",
           "D1": "Bundesliga", "I1": "Serie A", "F1": "Ligue 1", "N1": "Eredivisie", "P1": "Primeira Liga"}
ONE_X_TWO = {"open": [("PSH", "PSD", "PSA"), ("B365H", "B365D", "B365A"), ("AvgH", "AvgD", "AvgA")],
             "close": [("PSCH", "PSCD", "PSCA"), ("B365CH", "B365CD", "B365CA"), ("AvgCH", "AvgCD", "AvgCA")]}
OVER_UNDER = {"open": [("P>2.5", "P<2.5"), ("B365>2.5", "B365<2.5"), ("Avg>2.5", "Avg<2.5")],
              "close": [("PC>2.5", "PC<2.5"), ("B365C>2.5", "B365C<2.5"), ("AvgC>2.5", "AvgC<2.5")]}
ODDS_COLUMNS = ["o_h", "o_d", "o_a", "c_h", "c_d", "c_a", "o_over", "o_under", "c_over", "c_under"]


def season_code(start_year: int) -> str:
    """The folder name of a season: 2023 -> '2324'."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def current_season(today: date) -> int:
    """Start year of the season running on `today` (seasons begin in July or August)."""
    return today.year if today.month >= 7 else today.year - 1


def download(url: str, path: Path) -> None:
    """Fetch one CSV into path. Refuses anything that is not a football-data CSV (an error page, say)."""
    request = urllib.request.Request(url, headers={"User-Agent": "iddia-lab/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        body = response.read()
    if b"HomeTeam" not in body[:2000]:
        raise ValueError(f"{url} did not return a football-data CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(body)
    tmp.replace(path)


def _stale(path: Path, max_age_s: float) -> bool:
    return not path.exists() or time.time() - path.stat().st_mtime > max_age_s


def fetch(leagues: list[str], seasons: list[int], cache: Path, today: date | None = None,
          fetcher: Callable[[str, Path], None] = download, max_age_days: float = 1.0) -> list[Path]:
    """Make sure every league-season file is in the cache and return their paths.

    Finished seasons are downloaded once. The running season is refreshed when older than
    max_age_days. If a refresh fails but an older copy exists, the older copy is used.
    """
    today = today or date.today()
    paths = []
    for season in seasons:
        for league in leagues:
            path = cache / season_code(season) / f"{league}.csv"
            running = season >= current_season(today)
            if not path.exists() or (running and _stale(path, max_age_days * 86400)):
                url = f"{BASE}/mmz4281/{season_code(season)}/{league}.csv"
                try:
                    fetcher(url, path)
                except Exception as error:
                    if not path.exists():
                        raise RuntimeError(
                            f"could not download {league} {season}: {error}\n"
                            f"If your network blocks the site, download it by hand (a browser or a VPN) from\n"
                            f"  {url}\nand save it as\n  {path}\nThen run the command again: files already there are used.") from error
                    print(f"warning: {league} {season} not refreshed ({error}); using the saved copy")
            paths.append(path)
    return paths


def fetch_fixtures(cache: Path, fetcher: Callable[[str, Path], None] = download, max_age_hours: float = 6.0) -> Path:
    """The upcoming fixtures with current odds, refreshed when older than max_age_hours."""
    path = cache / "fixtures.csv"
    if _stale(path, max_age_hours * 3600):
        try:
            fetcher(f"{BASE}/fixtures.csv", path)
        except Exception as error:
            if not path.exists():
                raise RuntimeError(f"could not download the fixtures: {error}") from error
            print(f"warning: fixtures not refreshed ({error}); using the saved copy")
    return path


def read_raw(path: Path) -> pd.DataFrame:
    """One CSV as text-like columns. Some files are not UTF-8."""
    try:
        return pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")


def pick(raw: pd.DataFrame, groups: list[tuple[str, ...]]) -> np.ndarray:
    """For each row, the first column group whose odds are all present and above 1; NaN if none."""
    out = np.full((len(raw), len(groups[0])), np.nan)
    for columns in groups:
        if not all(c in raw.columns for c in columns):
            continue
        values = raw[list(columns)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        usable = np.isnan(out[:, 0]) & (values > 1).all(axis=1)
        out[usable] = values[usable]
    return out


def normalise(raw: pd.DataFrame) -> pd.DataFrame:
    """Columns: league, date, home, away, hg, ag (NaN before kickoff), then ODDS_COLUMNS (decimal odds)."""
    goals = lambda c: pd.to_numeric(raw[c], errors="coerce") if c in raw else pd.Series(np.nan, index=raw.index)
    df = pd.DataFrame({
        "league": raw["Div"] if "Div" in raw else "",
        "date": pd.to_datetime(raw["Date"], dayfirst=True, format="mixed", errors="coerce"),
        "home": raw["HomeTeam"].astype(str).str.strip(), "away": raw["AwayTeam"].astype(str).str.strip(),
        "hg": goals("FTHG"), "ag": goals("FTAG")})
    for market, names in ((ONE_X_TWO, ("h", "d", "a")), (OVER_UNDER, ("over", "under"))):
        opening, closing = pick(raw, market["open"]), pick(raw, market["close"])
        closing = np.where(np.isnan(closing), opening, closing)
        for i, name in enumerate(names):
            df[f"o_{name}"], df[f"c_{name}"] = opening[:, i], closing[:, i]
    return df[df["date"].notna() & raw["HomeTeam"].notna()].reset_index(drop=True)


def load(paths: list[Path], league: str | None = None) -> pd.DataFrame:
    """All files, normalised, oldest first. Results only: matches without a score are left out."""
    frames = [normalise(read_raw(p)) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    if league:
        df = df[df["league"] == league]
    return df.dropna(subset=["hg", "ag"]).sort_values("date", kind="stable").reset_index(drop=True)
