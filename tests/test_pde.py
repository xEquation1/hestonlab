from dataclasses import replace

import numpy as np
import pytest

from hestonlab import Heston, Option, quad_price
from hestonlab.pde import Grid, _derivatives, pde_price, solve

strong = Heston(0.04, 2, 0.04, 0.3, -0.7)
weak = Heston(0.05, 0.8, 0.04, 0.8, -0.8)


def test_stencils_reproduce_polynomials():
    x = np.array([0.0, 0.05, 0.1, 0.2, 0.35, 1.0])
    d1, d2 = _derivatives(x)
    np.testing.assert_allclose(d1 @ x**2, 2 * x, atol=1e-14)
    np.testing.assert_allclose((d2 @ x**2)[1:-1], 2.0, atol=1e-14)


@pytest.mark.parametrize("p", [strong, weak])
@pytest.mark.parametrize(
    "k,t,kind",
    [
        (100, 1, "call"),
        (100, 1 / 365, "put"),
        (55, 0.2, "call"),
        (170, 1, "call"),
        (110, 5, "put"),
    ],
)
def test_pde_vs_inversion(k, t, kind, p):
    c = Option(100, k, t, 0.03, 0.01, kind)
    assert pde_price(c, p) == pytest.approx(quad_price(c, p), abs=0.012)


def test_refinement():
    c = Option(100, 100, 1, 0.05)
    ref = quad_price(c, weak)
    coarse = pde_price(c, weak, Grid(80, 32, 50))
    fine = pde_price(c, weak, Grid())
    assert abs(fine - ref) < 0.4 * abs(coarse - ref)


def test_boundary_and_expiry():
    c = Option(100, 115, 1, 0.04, kind="put")
    sol = solve(c, strong, Grid(50, 20, 50))
    np.testing.assert_allclose(sol.values[:, 0], 115 * c.discount)
    assert pde_price(replace(c, t=0), strong) == 15
    with pytest.raises(ValueError):
        sol.at(-1, 0.04)
    with pytest.raises(ValueError):
        pde_price(c, strong, Grid(v_max=0.02))
