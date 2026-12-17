"""Bookmaker prices: removing the margin, expected value and stake size."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def _power_row(odds: np.ndarray) -> np.ndarray:
    q = 1 / odds
    if np.isnan(q).any() or q.sum() <= 1:
        return q / q.sum() if not np.isnan(q).any() else np.full_like(q, np.nan)
    f = lambda k: (q ** k).sum() - 1
    hi = 2.0
    while f(hi) > 0 and hi < 1e3:
        hi *= 2
    return q ** brentq(f, 1.0, hi)


def devig(odds: np.ndarray, method: str = "power") -> np.ndarray:
    """Fair probabilities from decimal odds of mutually exclusive outcomes (last axis), summing to 1.

    "proportional" divides the implied probabilities by their sum. "power" raises them to a power
    k >= 1 that makes them sum to 1, which takes more margin off longshots, as bookmakers do.
    Rows with a missing price stay NaN.
    """
    odds = np.asarray(odds, dtype=float)
    if method == "proportional":
        q = 1 / odds
        return q / q.sum(axis=-1, keepdims=True)
    if method != "power":
        raise ValueError(f"unknown method {method}")
    if odds.ndim == 1:
        return _power_row(odds)
    return np.array([_power_row(row) for row in odds]).reshape(odds.shape)


def expected_value(p: float, odds: float) -> float:
    """Expected profit per unit staked at decimal odds when the true chance is p."""
    return p * odds - 1


def kelly_stake(p: float, odds: float, fraction: float = 0.25, cap: float = 0.05) -> float:
    """Share of the bankroll to stake: fractional Kelly, never negative, never above cap.

    Full Kelly is (p * odds - 1) / (odds - 1). It assumes p is exact; ours is an estimate, which is
    why only a quarter of it is used by default.
    """
    if odds <= 1 or not np.isfinite(p) or not np.isfinite(odds):
        return 0.0
    return float(np.clip(fraction * (p * odds - 1) / (odds - 1), 0.0, cap))
