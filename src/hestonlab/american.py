"""Longstaff-Schwartz training followed by independent policy evaluation."""

from dataclasses import dataclass
from math import exp

import numpy as np

from .core import Heston, Option
from .fourier import Real
from .monte_carlo import Estimate, states, summarize


def _basis(spot: Real, v: Real, c: Option, p: Heston) -> Real:
    """Low-order interactions of scaled spot and variance. Both are Markov states."""
    x = spot / c.strike - 1
    y = (v - p.theta) / max(p.theta, p.v0)
    return np.column_stack((np.ones_like(x), x, x * x, x**3, y, y * y, x * y, x * x * y))


@dataclass(frozen=True, slots=True)
class Policy:
    contract: Option
    model: Heston
    weights: tuple[Real | None, ...]  # date 0 is reserved for the initial decision
    immediate: bool

    def evaluate(self, *, paths: int, seed: int) -> Estimate:
        """Exercise forward in time. The evaluation seed must be independent."""
        c, p = self.contract, self.model
        steps = len(self.weights)
        alive = np.ones(paths, dtype=bool)
        pv = np.zeros(paths)
        if self.immediate:
            return summarize(np.full(paths, c.intrinsic, dtype=float))
        for i, (s, v) in enumerate(states(c, p, paths=paths, steps=steps, seed=seed)):
            if i == 0:
                continue
            payoff = np.maximum(c.sign * (s - c.strike), 0.0)
            if i == steps:
                exercise = np.flatnonzero(alive)
            else:
                w = self.weights[i]
                if w is None:
                    continue
                itm = np.flatnonzero(alive & (payoff > 0))
                continuation = _basis(s[itm], v[itm], c, p) @ w
                exercise = itm[payoff[itm] >= continuation]
            pv[exercise] = exp(-c.rate * i * c.t / steps) * payoff[exercise]
            alive[exercise] = False
        return summarize(pv)


def fit_policy(
    c: Option, p: Heston, *, paths: int = 20000, steps: int = 50, seed: int = 0
) -> Policy:
    """Fit the exercise decision on ITM training paths at each exercise time."""
    if steps < 1 or paths < 32:
        raise ValueError("Need at least one step and 32 training paths")
    history = list(states(c, p, paths=paths, steps=steps, seed=seed))
    future = np.maximum(c.sign * (history[-1][0] - c.strike), 0.0)
    df = exp(-c.rate * c.t / steps)
    weights: list[Real | None] = [None] * steps
    for i in range(steps - 1, 0, -1):
        future *= df
        s, v = history[i]
        now = c.sign * (s - c.strike)
        itm = np.flatnonzero(now > 0)
        # Skip an underpopulated exercise date instead of fitting to a few paths.
        if len(itm) < 32:
            continue
        x = _basis(s[itm], v[itm], c, p)
        w = np.linalg.lstsq(x, future[itm], rcond=1e-10)[0]
        weights[i] = np.asarray(w, dtype=np.float64)
        exercise = itm[now[itm] >= x @ w]
        future[exercise] = now[exercise]
    # Time zero is a single state. Never maximize against the test sample mean.
    return Policy(c, p, tuple(weights), bool(c.intrinsic >= df * future.mean()))


def lsm_price(
    c: Option,
    p: Heston,
    *,
    train: int = 20000,
    paths: int = 30000,
    steps: int = 50,
    seed: int = 0,
) -> Estimate:
    """A Bermudan policy estimate. SE is conditional on the fitted policy."""
    policy = fit_policy(c, p, paths=train, steps=steps, seed=seed)
    return policy.evaluate(paths=paths, seed=seed + 1)
