"""Black-Scholes with continuous dividend yield."""

from dataclasses import dataclass
from math import exp, expm1, isfinite, log, pi, sqrt

from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtr

from .core import Option


def _legs(c: Option) -> tuple[float, float]:
    return c.spot * exp(-c.dividend * c.t), c.strike * c.discount


def _otm(a: float, b: float, w: float) -> float:
    """Time value with a <= b, w = total standard deviation.

    Subtract the two small tails in log space. Price the ITM counterpart
    by parity so a small premium never comes from subtracting two large legs.
    """
    if w == 0:
        return 0.0
    d = log(a / b) / w + w / 2
    x = log(a) + log_ndtr(d)
    y = log(b) + log_ndtr(d - w)
    return exp(x) * (-expm1(min(0.0, y - x)))


def bs_price(c: Option, vol: float) -> float:
    if not isfinite(vol) or vol < 0:
        raise ValueError("Volatility must be finite and nonnegative")
    a, b = _legs(c)
    return max(0.0, c.sign * (a - b)) + _otm(min(a, b), max(a, b), vol * sqrt(c.t))


@dataclass(frozen=True, slots=True)
class Greeks:
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def bs_greeks(c: Option, vol: float) -> Greeks:
    """Calendar theta per year. Vega and rho per unit change (not per point)."""
    if c.t == 0 or not isfinite(vol) or vol <= 0:
        raise ValueError("Greeks require positive time and volatility")
    a, b = _legs(c)
    w = vol * sqrt(c.t)
    d1 = log(a / b) / w + w / 2
    density = exp(-0.5 * d1 * d1) / sqrt(2 * pi)
    n1 = c.sign * ndtr(c.sign * d1)
    n2 = c.sign * ndtr(c.sign * (d1 - w))
    return Greeks(
        a * n1 / c.spot,
        a * density / (c.spot**2 * w),
        a * density * sqrt(c.t),
        -a * density * vol / (2 * sqrt(c.t)) + c.dividend * a * n1 - c.rate * b * n2,
        c.t * b * n2,
    )


def implied_vol(c: Option, price: float) -> float:
    """Bracket the root in total standard deviation, even for very short tenors.

    Exact lower bound gives zero. At the upper bound no finite IV exists.
    Inputs rounded to intrinsic have already lost their volatility information.
    """
    if c.t == 0:
        raise ValueError("IV is undefined at expiry")
    a, b = _legs(c)
    lower = max(0.0, c.sign * (a - b))
    upper = a if c.sign == 1 else b
    if not isfinite(price) or not lower <= price < upper:
        raise ValueError(f"Price must be in [{lower}, {upper})")
    if price == lower:
        return 0.0
    a, b = min(a, b), max(a, b)
    target = price - lower

    def error(w: float) -> float:
        if w == 0:
            return -target
        if target <= 0.5 * a:
            return _otm(a, b, w) - target
        # Resolve the remaining distance to the upper bound directly.
        d = log(a / b) / w + w / 2
        return (upper - price) - (a * ndtr(-d) + b * ndtr(d - w))

    hi = 1.0
    while error(hi) < 0:
        hi *= 2
    return float(brentq(error, 0.0, hi, xtol=1e-14, rtol=1e-14, maxiter=200)) / sqrt(c.t)
