from dataclasses import replace
from math import exp

import numpy as np
import pytest

from hestonlab import Heston, Option, quad_price
from hestonlab.hedging import _account, compare_hedges, minimum_variance_delta
from hestonlab.pde import Grid, solve, time_slices

c = Option(100, 100, 0.5, 0.03)
p = Heston(0.04, 2.0, 0.04, 0.5, -0.75)


def test_mv_gradient_against_independent_bumps():
    ds = (quad_price(replace(c, spot=100.01), p) - quad_price(replace(c, spot=99.99), p)) / 0.02
    dv = (
        quad_price(c, replace(p, v0=0.04001)) - quad_price(c, replace(p, v0=0.03999))
    ) / 0.00002
    expected = ds + p.rho * p.xi * dv / c.spot
    actual = minimum_variance_delta(solve(c, p), p, np.array([100.0]), np.array([p.v0]))
    assert actual[0] == pytest.approx(expected, abs=0.001)


def test_cash_account_including_reinvested_yield_and_both_fees():
    stock = np.array([[100.0], [120.0]])
    shares = np.array([[0.6]])
    cash = _account(replace(c, dividend=0.02), 7.0, stock, shares)
    final = 0.6 * exp(0.02 * c.t) * 120 * c.discount
    assert cash.gross[0] == pytest.approx(7.0 - 60 + final - c.discount * 20)
    assert cash.turnover[0] == pytest.approx(60 + final)
    assert (cash.gross - cash.net(10))[0] == pytest.approx(0.001 * (60 + final))
    with pytest.raises(ValueError):
        cash.net(-1)


def test_paired_experiment():
    grid = Grid(120, 48, 64)
    runs = compare_hedges(c, p, paths=2500, grid=grid, schedules=(4, 32))
    bs, mv = runs[32].values()
    # This is a fixed simulation scenario, not a theorem for discrete hedging.
    assert mv.net(5).std() < bs.net(5).std()
    assert runs[4]["Minimum variance"].turnover.mean() < mv.turnover.mean()
    assert np.all(mv.net(5) <= mv.gross)
    assert sum(1 for _ in time_slices(c, p, grid)) == grid.nt + 1
    with pytest.raises(ValueError):
        compare_hedges(c, p, grid=grid, schedules=(5,))


def test_constant_variance_deltas_agree():
    result = compare_hedges(
        c, replace(p, xi=0), paths=1000, grid=Grid(200, 64, 32), schedules=(8,)
    )
    bs, mv = result[8].values()
    assert np.mean(abs(bs.gross - mv.gross)) < 0.02
