"""Discrete, self-financing hedges for a short European option."""

from dataclasses import dataclass
from math import exp, isfinite, sqrt

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import ndtr

from .black import implied_vol
from .core import Heston, Option
from .fourier import Real, quad_price
from .monte_carlo import states
from .pde import Grid, Solution, time_slices


def minimum_variance_delta(surface: Solution, p: Heston, spot: Real, variance: Real) -> Real:
    """G_S + rho*xi*G_v/S on a PDE slice. Fail explicitly outside the domain."""
    if np.any(spot <= 0):
        raise ValueError("Positive spot required")
    dv, ds = np.gradient(surface.values, surface.variances, surface.spots, edge_order=2)
    slopes = RegularGridInterpolator(
        (surface.variances, surface.spots), np.stack([ds, dv], axis=-1)
    )
    try:
        grad = slopes((variance, spot))
    except ValueError as exc:
        raise ValueError("Check hedge states and enlarge the PDE domain if necessary") from exc
    return grad[..., 0] + p.rho * p.xi * grad[..., 1] / spot


@dataclass(frozen=True, slots=True)
class Hedge:
    gross: Real  # discounted P&L, premium included
    turnover: Real  # discounted total traded notional, entry through unwind

    def net(self, bps: float) -> Real:
        if not isfinite(bps) or bps < 0:
            raise ValueError("Expected nonnegative one-way trading cost in basis points")
        return self.gross - (bps / 10000) * self.turnover


def _account(c: Option, premium: float, spots: Real, shares: Real) -> Hedge:
    """Reinvest the continuous yield into shares between hedge dates."""
    dt = c.t / len(shares)
    pv_stock = spots * np.exp(-c.rate * np.linspace(0, c.t, len(spots)))[:, None]
    carried = shares * exp(c.dividend * dt)
    gains = (carried * pv_stock[1:] - shares * pv_stock[:-1]).sum(axis=0)
    trades = np.vstack([shares[0], shares[1:] - carried[:-1], -carried[-1]])
    turnover = np.sum(abs(trades) * pv_stock, axis=0)
    payoff = np.maximum(c.sign * (spots[-1] - c.strike), 0.0)
    return Hedge(premium + gains - c.discount * payoff, turnover)


_GRID = Grid(nt=96)


def compare_hedges(
    c: Option,
    p: Heston,
    *,
    paths: int = 4096,
    grid: Grid = _GRID,
    schedules: tuple[int, ...] = (4, 12, 48),
    seed: int = 731,
) -> dict[int, dict[str, Hedge]]:
    """Share one risk-neutral QE path panel and one PDE solve across schedules.

    The PDE and simulation use grid.nt steps. Each schedule specifies the number
    of equal holding periods, including the final one before liquidation.
    """
    if c.t == 0 or paths < 2 or not schedules or any(n < 1 or grid.nt % n for n in schedules):
        raise ValueError("Need positive time, paths >=2 and schedules dividing grid.nt")
    premium = quad_price(c, p)
    vol = implied_vol(c, premium)
    if vol == 0:
        raise ValueError("No resolvable time value for the BS benchmark")
    dates = {i for n in schedules for i in range(0, grid.nt, grid.nt // n)}
    history = {
        i: state
        for i, state in enumerate(states(c, p, paths=paths, steps=grid.nt, seed=seed))
        if i in dates or i == grid.nt
    }
    black, minimum = {}, {}
    # PDE time runs in reverse. At each date the delta sees only current S,v.
    for j, surface in enumerate(time_slices(c, p, grid)):
        i = grid.nt - j
        if i not in dates:
            continue
        s, v = history[i]
        tau = c.t * j / grid.nt
        d1 = (np.log(s / c.strike) + (c.rate - c.dividend + 0.5 * vol**2) * tau) / (
            vol * sqrt(tau)
        )
        black[i] = c.sign * exp(-c.dividend * tau) * ndtr(c.sign * d1)
        minimum[i] = minimum_variance_delta(surface, p, s, v)
    results = {}
    for n in schedules:
        times = range(0, grid.nt, grid.nt // n)
        spots = np.stack([history[i][0] for i in [*times, grid.nt]])
        results[n] = {
            name: _account(c, premium, spots, np.stack([d[i] for i in times]))
            for name, d in (("Black-Scholes", black), ("Minimum variance", minimum))
        }
    return results
