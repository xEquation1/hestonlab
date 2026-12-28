import numpy as np
import pytest

from hestonlab import Heston, Option, quad_price
from hestonlab.american import fit_policy, lsm_price
from hestonlab.pde import Grid, pde_price, solve

p = Heston(0.04, 2, 0.04, 0.45, -0.6)


@pytest.mark.parametrize(
    "c",
    [
        Option(100, 100, 1, 0.06, kind="put"),
        Option(90, 100, 1, 0.06, kind="put"),
        Option(100, 95, 1, 0.02, 0.09),
    ],
)
def test_policy_vs_continuous_obstacle(c):
    euro = quad_price(c, p)
    american = pde_price(c, p, american=True)
    estimate = lsm_price(c, p, seed=42)
    assert american > max(euro, c.intrinsic)
    assert estimate.price > euro
    # Pricing a learned Bermudan policy adds exercise-grid and regression error.
    assert abs(estimate.price - american) < 3 * estimate.stderr + 0.10


def test_no_dividends_call():
    c = Option(100, 100, 1, 0.06)
    assert pde_price(c, p, american=True) == pytest.approx(quad_price(c, p), abs=0.01)


def test_obstacle_and_initial_exercise():
    c = Option(50, 100, 1, 0.06, kind="put")
    sol = solve(c, p, Grid(90, 36, 50), american=True)
    assert np.all(sol.values >= np.maximum(100 - sol.spots, 0.0))
    policy = fit_policy(c, p, paths=3000, steps=15)
    assert policy.immediate
    assert policy.evaluate(paths=1000, seed=5).price == 50
    assert sol.at(50, p.v0) == pytest.approx(50.0, abs=0.001)


def test_no_early_exercise_dates():
    c = Option(100, 100, 0.5, 0.02, kind="put")
    est = lsm_price(c, p, steps=1, train=2000, paths=30000)
    # Only one QE time step, so this checks against a direct simulation of that step.
    from hestonlab.monte_carlo import mc_price

    direct = mc_price(c, p, steps=1, paths=30000, seed=1, antithetic=False, control=False)
    assert est.price == pytest.approx(direct.price, abs=1e-12)
