from dataclasses import replace
from math import exp

import pytest

from hestonlab import Option, bs_greeks, bs_price, implied_vol


def test_textbook_and_parity():
    c = Option(100, 100, 1, 0.05)
    assert bs_price(c, 0.2) == pytest.approx(10.450583572185565, abs=1e-12)
    c = replace(c, dividend=0.08)
    assert bs_price(c, 0.33) - bs_price(replace(c, kind="put"), 0.33) == pytest.approx(
        100 * (exp(-0.08) - exp(-0.05))
    )


@pytest.mark.parametrize("kind", ["call", "put"])
def test_sensitivities(kind):
    c = Option(95, 104, 1.7, -0.01, 0.025, kind)
    g = bs_greeks(c, 0.3)

    def bump(field, h):
        return bs_price(replace(c, **{field: getattr(c, field) + h}), 0.3)

    def D(field, h=1e-5):
        return (bump(field, h) - bump(field, -h)) / (2 * h)

    assert g.delta == pytest.approx(D("spot"))
    h = 0.02
    assert g.gamma == pytest.approx(
        (bump("spot", h) + bump("spot", -h) - 2 * bs_price(c, 0.3)) / h**2
    )
    assert g.theta == pytest.approx(-D("t"))
    assert g.rho == pytest.approx(D("rate"))
    assert g.vega == pytest.approx((bs_price(c, 0.30001) - bs_price(c, 0.29999)) / 2e-5)


@pytest.mark.parametrize(
    "k,t,v,kind",
    [
        (100, 1e-6, 1.2, "call"),
        (400, 0.1, 0.2, "call"),
        (20, 0.4, 0.27, "put"),
        (100, 0.02, 12, "put"),
        (50, 10, 0.6, "call"),
        (100, 1, 9, "put"),
    ],
)
def test_roundtrip(k, t, v, kind):
    c = Option(100, k, t, -0.01, 0.012, kind)
    assert implied_vol(c, bs_price(c, v)) == pytest.approx(v, abs=2e-9)


def test_bounds():
    c = Option(100, 80, 1)
    assert implied_vol(c, 20) == 0
    for invalid in [19.99, 100, float("nan")]:
        with pytest.raises(ValueError):
            implied_vol(c, invalid)
    assert bs_price(replace(c, t=0), 0.2) == 20
    assert bs_price(c, 0) == 20
    with pytest.raises(ValueError):
        implied_vol(replace(c, t=0), 20)
    with pytest.raises(ValueError):
        bs_greeks(c, 0)
    with pytest.raises(ValueError):
        replace(c, kind="bad")
