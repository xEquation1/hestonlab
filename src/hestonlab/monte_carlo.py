"""Log-stock full truncation Euler and Andersen QE with martingale correction."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import exp, expm1, sqrt
from typing import Literal

import numpy as np
from scipy.special import ndtr

from .black import bs_greeks
from .core import Heston, Option
from .fourier import Real, integrated_variance

Scheme = Literal["euler", "qe"]


@dataclass(frozen=True, slots=True)
class Estimate:
    price: float
    stderr: float
    samples: int

    @property
    def ci95(self) -> tuple[float, float]:
        """Normal approximation, sampling error only."""
        return self.price - 1.96 * self.stderr, self.price + 1.96 * self.stderr


def summarize(values: Real, paired: bool = False) -> Estimate:
    if paired:
        first, second = np.split(values, 2)
        values = 0.5 * (first + second)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Need at least two finite independent draws")
    return Estimate(
        float(values.mean()), float(values.std(ddof=1) / sqrt(len(values))), len(values)
    )


def _qe_variance(v: Real, z: Real, dt: float, p: Heston, A: float) -> tuple[Real, Real]:
    """Sample the CIR proxy and return log E[exp(A v_next) | v] analytically."""
    decay = exp(-p.kappa * dt)
    loss = -expm1(-p.kappa * dt)
    m = p.theta * loss + v * decay
    s2 = p.xi**2 * loss / p.kappa * (v * decay + 0.5 * p.theta * loss)
    psi = s2 / m**2
    small = psi <= 1.5
    nxt, log_mgf = np.empty_like(v), np.empty_like(v)

    # Branch one: a(b+Z)^2, matching mean and variance.
    two = 2.0 / psi[small]
    b2 = two - 1 + np.sqrt(two * (two - 1))
    a = m[small] / (1 + b2)
    if np.any(2 * A * a >= 1):
        raise ArithmeticError("QE quadratic moment diverges. Reduce the time step.")
    nxt[small] = a * (np.sqrt(b2) + z[small]) ** 2
    log_mgf[small] = -0.5 * np.log1p(-2 * A * a) + A * a * b2 / (1 - 2 * A * a)

    # Branch two: point mass at zero plus an exponential tail.
    large = ~small
    prob = (psi[large] - 1) / (psi[large] + 1)
    beta = (1 - prob) / m[large]
    if np.any(beta <= A):
        raise ArithmeticError("QE exponential moment diverges. Reduce the time step.")
    # Phi(-Z) is more accurate than 1 - Phi(Z) in the tail.
    nxt[large] = np.maximum(np.log((1 - prob) / ndtr(-z[large])), 0.0) / beta
    log_mgf[large] = np.log1p((1 - prob) * A / (beta - A))
    return nxt, log_mgf


def states(
    c: Option,
    p: Heston,
    *,
    paths: int,
    steps: int,
    seed: int = 0,
    scheme: Scheme = "qe",
    antithetic: bool = False,
) -> Iterator[tuple[Real, Real]]:
    """Yield (S,v) at t=0 and after each step. Treat yielded arrays as read-only."""
    if paths < 1 or steps < 1 or (antithetic and paths % 2) or scheme not in ("qe", "euler"):
        raise ValueError("Invalid scheme, steps or path count (pairs require even paths)")
    rng = np.random.default_rng(seed)
    size = paths // 2 if antithetic else paths
    dt = c.t / steps
    drift = (c.rate - c.dividend) * dt
    spot = np.full(paths, c.spot, dtype=float)
    v = np.full(paths, p.v0, dtype=float)
    yield spot, v
    if c.t == 0:
        for _ in range(steps):
            yield spot, v
        return

    k2 = p.rho / p.xi * (1 + 0.5 * p.kappa * dt) - 0.25 * dt if p.xi else 0.0
    k3 = 0.5 * (1 - p.rho**2) * dt
    for _ in range(steps):
        z = rng.standard_normal((2, size))
        if antithetic:
            z = np.concatenate((z, -z), axis=1)
        zv, perp = z
        if p.xi == 0:
            # Exact integrated variance over a deterministic CIR step.
            h = -expm1(-p.kappa * dt) / p.kappa
            area = p.theta * dt + (v - p.theta) * h
            log_return = drift - 0.5 * area + np.sqrt(area) * perp
            v = p.theta + (v - p.theta) * exp(-p.kappa * dt)
        elif scheme == "euler":
            pos = np.maximum(v, 0.0)
            root = np.sqrt(pos * dt)
            zs = p.rho * zv + sqrt(1 - p.rho**2) * perp
            log_return = drift - 0.5 * pos * dt + root * zs
            # Keep the latent, possibly negative state; truncate coefficients only.
            v = v + p.kappa * (p.theta - pos) * dt + p.xi * root * zv
        else:
            nxt, log_mgf = _qe_variance(v, zv, dt, p, k2 + 0.5 * k3)
            log_return = (
                drift + k2 * nxt - log_mgf - 0.5 * k3 * v + np.sqrt(k3 * (v + nxt)) * perp
            )
            v = nxt
        spot = spot * np.exp(log_return)
        yield spot, np.maximum(v, 0.0)


def mc_price(
    c: Option,
    p: Heston,
    *,
    paths: int = 20000,
    steps: int = 64,
    seed: int = 0,
    scheme: Scheme = "qe",
    antithetic: bool = True,
    control: bool = True,
) -> Estimate:
    """European estimator. The fixed stock-control coefficient avoids fitting bias."""
    for spot, _ in states(  # noqa: B007 - consume only the final state
        c, p, paths=paths, steps=steps, seed=seed, scheme=scheme, antithetic=antithetic
    ):
        pass
    payoff = np.maximum(c.sign * (spot - c.strike), 0.0)
    if control and c.t > 0:
        beta = bs_greeks(c, sqrt(integrated_variance(c.t, p) / c.t)).delta
        payoff -= beta * (spot - c.forward)
    return summarize(c.discount * payoff, antithetic)
