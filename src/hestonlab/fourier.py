"""Two different Fourier inversions of X = log(S_T / F)."""

import warnings
from math import exp, expm1, log, pi, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import IntegrationWarning, quad

from .black import bs_price
from .core import Heston, Option

Real = NDArray[np.float64]
Complex = NDArray[np.complex128]


def integrated_variance(t: float, p: Heston) -> float:
    """E[integral v ds], including the deterministic-variance limit."""
    return p.theta * t - (p.v0 - p.theta) * expm1(-p.kappa * t) / p.kappa


def _affine(u: Complex, t: float, p: Heston) -> tuple[Complex, Complex]:
    """Return C,D such that log phi = C + D v0 on the pricing contours."""
    z = u * (u + 1j)
    if p.xi == 0:
        h = -expm1(-p.kappa * t) / p.kappa
        return -0.5 * z * p.theta * (t - h), -0.5 * z * h
    b = p.kappa - 1j * p.rho * p.xi * u
    d = np.sqrt(b * b + p.xi**2 * z)
    # Rationalize b-d, cancel 1-g and use exp(-dt), never exp(+dt).
    # The identically zero Riccati solution handles u=0,-i, even if b+d=0.
    at_moment = z == 0
    d = np.where(at_moment, p.kappa, d)
    m = -(p.xi**2) * z / np.where(at_moment, 1.0, b + d)
    h = -np.expm1(-d * t) / (2 * d)
    w = m * h
    # log(1+w) in polar form preserves real terms below machine epsilon.
    log_ratio = 0.5 * np.log1p(2 * w.real + abs(w) ** 2) + 1j * np.angle(1 + w)
    return (p.kappa * p.theta / p.xi**2) * (m * t - 2 * log_ratio), -z * h / (1 + w)


def characteristic(u: ArrayLike, t: float, p: Heston) -> Complex:
    """Little Trap characteristic function of log-forward return, scalar or array."""
    if t < 0 or not np.isfinite(t):
        raise ValueError("Invalid maturity")
    c, d = _affine(np.asarray(u, dtype=np.complex128), t, p)
    return np.asarray(np.exp(c + d * p.v0))


def _checked(c: Option, value: float) -> float:
    lo = max(c.sign * (c.forward - c.strike) * c.discount, 0.0)
    hi = c.discount * (c.forward if c.sign == 1 else c.strike)
    tol = 2e-10 * max(c.spot, c.strike)
    if not np.isfinite(value) or value < lo - tol or value > hi + tol:
        raise ArithmeticError("Price outside bounds, refine the inversion")
    return float(np.clip(value, lo, hi))


def quad_price(c: Option, p: Heston, *, tol: float = 1e-10) -> float:
    """Lewis inversion with a Black-Scholes control. tol is in normalized units."""
    if tol <= 0:
        raise ValueError("Tolerance must be positive")
    if c.t == 0:
        return c.intrinsic
    ivar = integrated_variance(c.t, p)
    base = bs_price(c, sqrt(ivar / c.t))
    if p.xi == 0:
        return base
    x = log(c.forward / c.strike)
    scale = sqrt(ivar)

    def integrand(y: float) -> float:
        u = y / scale
        den = u * u + 0.25
        diff = characteristic(u - 0.5j, c.t, p).item() - exp(-0.5 * ivar * den)
        return float((np.exp(1j * u * x) * diff).real) / (den * scale)

    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        correction = quad(integrand, 0, np.inf, epsabs=tol, epsrel=tol, limit=800)[0]
    return _checked(c, base - c.discount * sqrt(c.forward * c.strike) * correction / pi)


def _put_coefficients(k: Real, a: float, b: float, u: Real) -> Real:
    """Cosine integrals of (k - exp(x))^+ for a vector of strike/forward ratios."""
    stop = np.clip(np.log(k), a, b)[:, None]
    phase = (stop - a) * u
    sine = np.sin(phase)
    psi = np.empty_like(sine)
    psi[:, 0] = stop[:, 0] - a
    psi[:, 1:] = sine[:, 1:] / u[1:]
    chi = (np.exp(stop) * (np.cos(phase) + u * sine) - exp(a)) / (1 + u * u)
    return 2 / (b - a) * (k[:, None] * psi - chi)


def cos_puts(
    k: ArrayLike, t: float, p: Heston, *, terms: int = 2048, width: float = 14.0
) -> Real:
    """Undiscounted puts per unit forward, shared transform across strikes."""
    ratios = np.atleast_1d(np.asarray(k, dtype=float))
    if ratios.ndim != 1 or np.any(ratios <= 0) or not np.isfinite(ratios).all():
        raise ValueError("Expected positive strike ratios")
    if terms < 8 or width <= 0 or t < 0:
        raise ValueError("Invalid terms, width or maturity")
    if t == 0:
        return np.maximum(ratios - 1.0, 0.0)
    ivar = integrated_variance(t, p)
    # Widen the Gaussian interval for persistent shocks to variance. Heuristic.
    shock = -p.xi * expm1(-p.kappa * t) / p.kappa
    radius = width * (sqrt(ivar) * (1 + 0.5 * shock) + 0.3 * shock)
    a, b = -0.5 * ivar - radius, -0.5 * ivar + radius
    u = np.arange(terms) * pi / (b - a)
    weights = (characteristic(u, t, p) * np.exp(-1j * u * a)).real
    weights[0] *= 0.5
    return _put_coefficients(ratios, a, b, u) @ weights


def cos_price(c: Option, p: Heston, *, terms: int = 2048, width: float = 14.0) -> float:
    """Price puts directly and calls by parity to bound the integrated payoff."""
    if c.t == 0:
        return c.intrinsic
    put = c.forward * cos_puts([c.strike / c.forward], c.t, p, terms=terms, width=width)[0]
    return _checked(c, c.discount * (put + (c.forward - c.strike if c.kind == "call" else 0.0)))
