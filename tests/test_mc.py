import numpy as np
import pytest

from hestonlab import Heston, Option, quad_price
from hestonlab.monte_carlo import _qe_variance, mc_price, states, summarize

p = Heston(0.04, 1.8, 0.04, 0.55, -0.65)


@pytest.mark.parametrize("scheme", ["qe", "euler"])
@pytest.mark.parametrize(
    "c",
    [
        Option(100, 100, 1, 0.03, 0.01),
        Option(100, 85, 0.25, kind="put"),
        Option(100, 130, 2, 0.02),
    ],
)
def test_european(scheme, c):
    assert p.feller_margin < 0
    est = mc_price(c, p, paths=16000, steps=96, seed=334, scheme=scheme)
    assert abs(est.price - quad_price(c, p)) < 4 * est.stderr + (
        0.04 if scheme == "qe" else 0.12
    )
    assert est.samples == 8000


@pytest.mark.parametrize("initial", [0.0, 0.15])
def test_qe_conditional_moments_both_branches(initial):
    n = 150000
    dt = 0.1
    v, log_mgf = _qe_variance(
        np.full(n, initial), np.random.default_rng(21).normal(size=n), dt, p, -1.2
    )
    assert v.min() >= 0
    e = np.exp(-p.kappa * dt)
    assert v.mean() == pytest.approx(p.theta + (initial - p.theta) * e, rel=0.025)
    assert v.var() == pytest.approx(
        p.xi**2 * (1 - e) / p.kappa * (initial * e + 0.5 * p.theta * (1 - e)), rel=0.04
    )
    assert np.exp(-1.2 * v).mean() == pytest.approx(np.exp(log_mgf[0]), abs=0.0008)


def test_variance_reduction_and_paired_error():
    c = Option(100, 100, 1)
    plain = mc_price(c, p, paths=8000, steps=16, antithetic=False, control=False)
    reduced = mc_price(c, p, paths=8000, steps=16, antithetic=False)
    assert reduced.stderr < plain.stderr
    pair = summarize(np.array([1, 2, 7, 4]), True)
    assert pair.stderr == 0.5
    assert pair.ci95[0] < pair.price < pair.ci95[1]
    with pytest.raises(ValueError):
        mc_price(c, p, paths=7)


def test_martingale_and_deterministic_limit():
    c = Option(100, 110, 1, 0.07, 0.02, "put")
    for s, v in states(c, p, paths=50000, steps=8, antithetic=True):  # noqa: B007
        assert v.min() >= 0
    assert abs(s.mean() - c.forward) < 4 * s.std() / np.sqrt(len(s))
    deterministic = Heston(0.02, 2, 0.08, 0, -0.7)
    est = mc_price(c, deterministic, steps=2)
    assert abs(est.price - quad_price(c, deterministic)) < 4 * est.stderr
