from dataclasses import replace
from math import sqrt

import numpy as np
import pytest

from hestonlab import Heston, Option, bs_price, characteristic, cos_price, quad_price
from hestonlab.fourier import integrated_variance

base = Heston(0.04, 2, 0.04, 0.3, -0.7)
rough = Heston(0.05, 0.8, 0.04, 0.8, -0.8)
positive = Heston(0.04, 0.4, 0.03, 0.9, 0.8)


@pytest.mark.parametrize("p", [base, rough, positive, replace(base, xi=0)])
def test_cf_identities(p):
    u = np.array([0.0, 0.1, 1.0, 10.0, 100.0])
    np.testing.assert_allclose(characteristic([0, -1j], 5, p), 1.0, atol=1e-14)
    np.testing.assert_allclose(characteristic(-u, 2, p), characteristic(u, 2, p).conj())
    np.testing.assert_allclose(characteristic(u, 0, p), 1.0, atol=1e-14)
    assert np.max(abs(characteristic(u, 2, p))) <= 1 + 1e-13


@pytest.mark.parametrize("pricer", [cos_price, quad_price])
def test_oracle_and_limits(pricer):
    c = Option(100, 100, 1, 0.05)
    # Reproduce with scripts/benchmark_ql.py and QuantLib 1.44.1.
    assert pricer(c, base) == pytest.approx(10.39421856515, abs=1e-9)
    assert pricer(replace(c, t=0, strike=82), base) == 18.0
    for xi in [0.0, 1e-7]:
        p = replace(base, theta=0.08, xi=xi)
        assert pricer(c, p) == pytest.approx(
            bs_price(c, sqrt(integrated_variance(c.t, p) / c.t)), abs=2e-6
        )


@pytest.mark.parametrize("p", [base, rough, positive])
@pytest.mark.parametrize(
    "strike,t,kind",
    [
        (100, 1 / 365, "call"),
        (50, 0.1, "put"),
        (185, 0.5, "call"),
        (50, 1, "call"),
        (200, 2, "put"),
        (130, 10, "put"),
        (100, 1, "call"),
    ],
)
def test_inversions(p, strike, t, kind):
    c = Option(100, strike, t, 0.03, 0.01, kind)
    assert cos_price(c, p) == pytest.approx(quad_price(c, p), abs=2e-6)


def test_zero_variance_start_and_feller():
    p = replace(rough, v0=0.0)
    assert p.feller_margin < 0
    c = Option(100, 100, 1)
    assert cos_price(c, p, terms=4096) == pytest.approx(quad_price(c, p), abs=2e-6)
    with pytest.raises(ValueError):
        replace(p, rho=1.01)
