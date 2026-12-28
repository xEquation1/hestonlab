"""Backward Heston PDE in spot and variance. Time runs from payoff to today."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import asinh, exp

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu

from .core import Heston, Option
from .fourier import Real


@dataclass(frozen=True, slots=True)
class Grid:
    """Interval counts. s_max is a multiple of strike, v_max an absolute variance."""

    ns: int = 160
    nv: int = 64
    nt: int = 100
    s_max: float | None = None
    v_max: float | None = None


@dataclass(frozen=True, slots=True)
class Solution:
    spots: Real
    variances: Real
    values: Real  # shape (nv+1, ns+1)

    def at(self, spot: float, variance: float) -> float:
        """Bilinear interpolation inside the computed domain."""
        if not 0 <= spot <= self.spots[-1] or not 0 <= variance <= self.variances[-1]:
            raise ValueError("Outside PDE grid")
        j = min(int(np.searchsorted(self.variances, variance)), len(self.variances) - 1)
        j = max(j, 1)
        weight = (variance - self.variances[j - 1]) / (
            self.variances[j] - self.variances[j - 1]
        )
        row = (1 - weight) * self.values[j - 1] + weight * self.values[j]
        return float(np.interp(spot, self.spots, row))


def _mesh(c: Option, p: Heston, g: Grid) -> tuple[Real, Real]:
    if g.ns < 12 or g.nv < 6 or g.nt < 2:
        raise ValueError("PDE grid too small")
    top = g.s_max if g.s_max is not None else max(5.0, 2 * c.spot / c.strike)
    cap = (
        g.v_max
        if g.v_max is not None
        else max(1.0, 5 * p.theta, 3 * p.v0, 1.5 * p.xi**2 / p.kappa)
    )
    if top <= max(1.0, c.spot / c.strike) or cap <= p.v0:
        raise ValueError("The domain must contain the strike and initial state")
    # Allocate a node exactly at the payoff kink. Concentrate v nodes near zero.
    scale = min(0.2, max(0.012, 1.6 * np.sqrt(c.t * (p.v0 + p.theta) * 0.5)))
    left, right = asinh(1 / scale), asinh((top - 1) / scale)
    cut = max(2, min(g.ns - 2, round(g.ns * left / (left + right))))
    x = np.r_[np.linspace(-left, 0, cut + 1), np.linspace(0, right, g.ns - cut + 1)[1:]]
    s = c.strike * (1 + scale * np.sinh(x))
    s[0] = 0.0
    v_scale = max(0.01, 0.75 * max(p.v0, p.theta))
    v = v_scale * np.sinh(np.linspace(0, asinh(cap / v_scale), g.nv + 1))
    return s, v


def _derivatives(x: Real) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Three-point polynomial stencils on a nonuniform line."""
    n = len(x)
    first, second = sp.lil_matrix((n, n)), sp.lil_matrix((n, n))
    for i in range(1, n - 1):
        lft, rgt = x[i] - x[i - 1], x[i + 1] - x[i]
        first[i, i - 1 : i + 2] = [
            -rgt / (lft * (lft + rgt)),
            (rgt - lft) / (lft * rgt),
            lft / (rgt * (lft + rgt)),
        ]
        second[i, i - 1 : i + 2] = [
            2 / (lft * (lft + rgt)),
            -2 / (lft * rgt),
            2 / (rgt * (lft + rgt)),
        ]
    # At v=0 diffusion vanishes. At v_max assume zero curvature.
    for i, cols in [(0, [0, 1, 2]), (n - 1, [n - 3, n - 2, n - 1])]:
        dx = x[cols] - x[i]
        first[i, cols] = np.linalg.solve(np.vstack((np.ones(3), dx, dx**2)), [0.0, 1.0, 0.0])
    return first.tocsr(), second.tocsr()


def _operators(c: Option, p: Heston, s: Real, v: Real) -> tuple[sp.csr_matrix, ...]:
    """Flatten by rows with spot moving fastest. A0 mixed, A1 spot, A2 variance."""
    ds, dss = _derivatives(s)
    dv, dvv = _derivatives(v)
    S, V = sp.diags(s), sp.diags(v)
    Is, Iv = sp.eye(len(s)), sp.eye(len(v))
    # Both spot edges are prescribed separately. Set their generator rows to zero.
    edge = sp.diags(np.r_[0.0, np.ones(len(s) - 2), 0.0])
    active = sp.kron(Iv, edge)
    a0 = p.rho * p.xi * sp.kron(V @ dv, S @ ds)
    a1 = 0.5 * sp.kron(V, S @ S @ dss) + sp.kron(
        Iv, (c.rate - c.dividend) * S @ ds - 0.5 * c.rate * Is
    )
    a2 = sp.kron(
        0.5 * p.xi**2 * V @ dvv + p.kappa * sp.diags(p.theta - v) @ dv - 0.5 * c.rate * Iv, Is
    )
    return tuple((active @ a).tocsr() for a in (a0, a1, a2))


def time_slices(
    c: Option, p: Heston, grid: Grid = Grid(), *, american: bool = False
) -> Iterator[Solution]:
    """Craig-Sneyd with two initial half steps of first-order Douglas damping."""
    s, v = _mesh(c, p, grid)
    payoff = np.maximum(c.sign * (s - c.strike), 0.0)
    u = np.tile(payoff, len(v))
    obstacle = u.copy()
    multiplier = np.zeros_like(u)
    yield Solution(s, v, u.reshape(len(v), -1))
    if c.t == 0:
        return
    a0, a1, a2 = _operators(c, p, s, v)
    dt = c.t / grid.nt
    # theta=1 with dt/2 and theta=1/2 with dt share the same factorization.
    lhs = sp.eye(len(u), format="csc")
    lu1, lu2 = [splu((lhs - 0.5 * dt * a).tocsc()) for a in (a1, a2)]

    def sweep(rhs: Real, f1: Real, f2: Real) -> Real:
        y1 = lu1.solve(rhs - 0.5 * dt * f1)
        return lu2.solve(y1 - 0.5 * dt * f2)

    for step in range(grid.nt + 1):
        h = 0.5 * dt if step < 2 else dt
        tau = 0.5 * dt if step == 0 else step * dt
        f1, f2 = a1 @ u, a2 @ u
        y0 = u + h * (a0 @ u + f1 + f2 + multiplier)
        boundary = c.sign * (
            s[[0, -1]] * exp(-c.dividend * tau) - c.strike * exp(-c.rate * tau)
        )
        if american:
            boundary = np.maximum(boundary, payoff[[0, -1]])
        y0.reshape(len(v), -1)[:, [0, -1]] = np.maximum(boundary, 0.0)

        y = sweep(y0, f1, f2)
        if step >= 2:
            y = sweep(y0 + 0.5 * dt * (a0 @ (y - u)), f1, f2)
        if american:
            # Ikonen-Toivanen splitting: remove the old source, then solve
            # the local obstacle/complementarity conditions point by point.
            trial = y - h * multiplier
            u = np.maximum(trial, obstacle)
            multiplier = (u - trial) / h
        else:
            u = y
        if step >= 1:
            if not np.isfinite(u).all():
                raise ArithmeticError("PDE failed to produce finite values")
            yield Solution(s, v, u.reshape(len(v), -1))


def solve(c: Option, p: Heston, grid: Grid = Grid(), *, american: bool = False) -> Solution:
    """Consume the backward time slices, keeping only today's surface."""
    for solution in time_slices(c, p, grid, american=american):  # noqa: B007
        pass
    return solution


def pde_price(c: Option, p: Heston, grid: Grid = Grid(), *, american: bool = False) -> float:
    if c.t == 0:
        return c.intrinsic
    return solve(c, p, grid, american=american).at(c.spot, p.v0)
