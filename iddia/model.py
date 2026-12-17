"""Dixon-Coles goal model: every team has an attack and a defence strength, the home side a bonus.

Goals of the home side ~ Poisson(exp(mu + home + attack[h] + weak[a])) and of the away side
~ Poisson(exp(mu + attack[a] + weak[h])), where `weak` is how many more goals a team concedes
(higher = worse defence). Dixon and Coles' rho nudges the 0-0, 1-0, 0-1 and 1-1 scores, which plain
Poisson gets wrong. Older matches count for less (half_life_days), and a small ridge pulls teams with
few matches towards the league average.

Only matches before ref_date are used, so a fit can be dated for a backtest.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

MAX_GOALS = 10
RHO_LIMIT = 0.3


@dataclass(frozen=True)
class Model:
    teams: tuple[str, ...]
    attack: np.ndarray
    weak: np.ndarray
    mu: float
    home: float
    rho: float

    def knows(self, team: str) -> bool:
        return team in self.teams

    def rates(self, home: str, away: str) -> tuple[float, float]:
        """Expected goals of the home and away side."""
        h, a = self.teams.index(home), self.teams.index(away)
        return (float(np.exp(self.mu + self.home + self.attack[h] + self.weak[a])),
                float(np.exp(self.mu + self.attack[a] + self.weak[h])))

    def predict(self, home: str, away: str) -> dict[str, float]:
        """Probabilities of a home win, draw, away win, over/under 2.5 goals and both teams scoring."""
        lam, nu = self.rates(home, away)
        return probabilities(score_matrix(lam, nu, self.rho)) | {"xg_home": lam, "xg_away": nu}


def score_matrix(lam: float, nu: float, rho: float, max_goals: int = MAX_GOALS) -> np.ndarray:
    """Chance of each score: row = home goals, column = away goals. lam, nu: expected goals. Sums to 1."""
    g = np.arange(max_goals + 1)
    m = poisson.pmf(g, lam)[:, None] * poisson.pmf(g, nu)[None, :]
    m[0, 0] *= max(1 - lam * nu * rho, 1e-10)
    m[0, 1] *= max(1 + lam * rho, 1e-10)
    m[1, 0] *= max(1 + nu * rho, 1e-10)
    m[1, 1] *= max(1 - rho, 1e-10)
    return m / m.sum()


def probabilities(m: np.ndarray) -> dict[str, float]:
    """Market probabilities from a score matrix."""
    total = np.add.outer(np.arange(m.shape[0]), np.arange(m.shape[1]))
    over = float(m[total >= 3].sum())
    return {"p_h": float(np.tril(m, -1).sum()), "p_d": float(np.trace(m)), "p_a": float(np.triu(m, 1).sum()),
            "p_over": over, "p_under": 1 - over, "p_btts": float(m[1:, 1:].sum())}


def fit(matches: pd.DataFrame, ref_date: pd.Timestamp, half_life_days: float = 365.0, ridge: float = 0.5,
        window_days: float = 1500.0) -> Model:
    """Fit on matches played before ref_date (columns date, home, away, hg, ag), newest weighing most."""
    ref_date = pd.Timestamp(ref_date)
    d = matches[(matches["date"] < ref_date) & (matches["date"] >= ref_date - pd.Timedelta(days=window_days))]
    if len(d) < 30:
        raise ValueError(f"only {len(d)} matches before {ref_date.date()}: not enough to fit")
    teams = tuple(sorted(set(d["home"]) | set(d["away"])))
    index = {t: i for i, t in enumerate(teams)}
    h, a = d["home"].map(index).to_numpy(), d["away"].map(index).to_numpy()
    x, y = d["hg"].to_numpy(float), d["ag"].to_numpy(float)
    w = 0.5 ** ((ref_date - d["date"]).dt.days.to_numpy() / half_life_days)
    n = len(teams)

    def unpack(theta: np.ndarray):
        att, weak = theta[:n] - theta[:n].mean(), theta[n:2 * n] - theta[n:2 * n].mean()
        return att, weak, theta[2 * n], theta[2 * n + 1], theta[2 * n + 2]

    def loss(theta: np.ndarray) -> float:
        att, weak, mu, home, rho = unpack(theta)
        lam, nu = np.exp(mu + home + att[h] + weak[a]), np.exp(mu + att[a] + weak[h])
        tau = np.ones(len(d))
        tau[(x == 0) & (y == 0)] = (1 - lam * nu * rho)[(x == 0) & (y == 0)]
        tau[(x == 0) & (y == 1)] = (1 + lam * rho)[(x == 0) & (y == 1)]
        tau[(x == 1) & (y == 0)] = (1 + nu * rho)[(x == 1) & (y == 0)]
        tau[(x == 1) & (y == 1)] = 1 - rho
        ll = x * np.log(lam) - lam + y * np.log(nu) - nu + np.log(np.clip(tau, 1e-10, None))
        return float(-(w * ll).sum() + ridge * ((att ** 2).sum() + (weak ** 2).sum()))

    start = np.zeros(2 * n + 3)
    start[2 * n] = np.log(max(np.average(np.r_[x, y], weights=np.r_[w, w]), 0.1))
    bounds = [(-3, 3)] * (2 * n) + [(None, None), (None, None), (-RHO_LIMIT, RHO_LIMIT)]
    result = minimize(loss, start, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
    att, weak, mu, home, rho = unpack(result.x)
    return Model(teams, att, weak, float(mu), float(home), float(rho))
