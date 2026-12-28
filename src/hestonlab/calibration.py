"""Unweighted least squares in Black volatility, with explicit diagnostics."""

from dataclasses import astuple, dataclass
from math import exp, isfinite, sqrt

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from .black import implied_vol
from .core import Heston, Option
from .fourier import Real, cos_puts, quad_price

PARAMETERS = ("v0", "kappa", "theta", "xi", "rho")
LOWER = np.array([0.0025, 0.08, 0.0025, 0.03, -0.95])
UPPER = np.array([2.25, 15.0, 2.25, 5.0, 0.95])


@dataclass(frozen=True, slots=True)
class Quote:
    """Time in years, x=log(strike/forward), iv in decimals."""

    t: float
    x: float
    iv: float
    name: str = ""

    def __post_init__(self) -> None:
        if self.t <= 0 or self.iv <= 0 or not all(map(isfinite, (self.t, self.x, self.iv))):
            raise ValueError("Invalid surface point")


@dataclass(frozen=True, slots=True)
class Fit:
    params: Heston
    rmse: float
    max_error: float
    condition: float
    active: tuple[str, ...]
    evaluations: int
    success: bool


def synthetic(p: Heston, *, noise: float = 0.001, seed: int = 7) -> list[Quote]:
    """Generate with quadrature so the COS fit cannot simply undo itself."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in (0.1, 0.25, 0.5, 1.0, 2.0):
        for z in np.linspace(-1.6, 1.6, 9):
            x = float(z * sqrt(p.v0 * t))
            c = Option(1.0, exp(x), t, kind="put" if x < 0 else "call")
            iv = implied_vol(c, quad_price(c, p))
            rows.append(Quote(t, x, iv + float(rng.normal(scale=noise))))
    return rows


def _black_invert(k: Real, t: Real, puts: Real) -> Real:
    """Vectorized bracketed inversion for the filtered, moderate-moneyness fit."""
    a, b = np.minimum(k, 1.0), np.maximum(k, 1.0)
    target = puts - np.maximum(k - 1.0, 0.0)
    if not np.isfinite(target).all() or np.any(target > a + 1e-8) or np.any(target < -1e-8):
        raise ArithmeticError(
            "COS price outside Black bounds. Increase terms or narrow search."
        )
    x = np.log(a / b)
    lo, hi = np.zeros_like(k), np.full_like(k, 20.0)
    for _ in range(48):
        w = 0.5 * (lo + hi)
        d = x / w + w / 2
        below = (a * ndtr(d) - b * ndtr(d - w)) < target
        lo, hi = np.where(below, w, lo), np.where(below, hi, w)
    return 0.5 * (lo + hi) / np.sqrt(t)


class Surface:
    """Group quotes by expiry so each strike slice needs only one transform."""

    def __init__(self, quotes: list[Quote], *, terms: int = 768) -> None:
        if not quotes:
            raise ValueError("Empty surface")
        self.t = np.array([q.t for q in quotes], dtype=float)
        self.k = np.exp([q.x for q in quotes])
        self.iv = np.array([q.iv for q in quotes])
        self.slices = [(float(t), np.flatnonzero(self.t == t)) for t in np.unique(self.t)]
        self.terms = terms

    def predict(self, p: Heston) -> Real:
        puts = np.empty_like(self.k)
        for t, idx in self.slices:
            puts[idx] = cos_puts(self.k[idx], t, p, terms=self.terms)
        return _black_invert(self.k, self.t, puts)

    def fit(self, start: Heston, *, max_evals: int = 120) -> Fit:
        if len(self.iv) < 5:
            raise ValueError("Need at least five quotes")

        def residual(x: Real) -> Real:
            return self.predict(Heston(*x)) - self.iv

        res = least_squares(
            residual,
            np.asarray(astuple(start), dtype=float),
            bounds=(LOWER, UPPER),
            x_scale="jac",
            max_nfev=max_evals,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
        )
        # Compare sensitivities to relative parameter changes (rho in absolute units).
        scale = np.r_[res.x[:4], 1.0]
        condition = float(np.linalg.cond(res.jac * scale))
        active = tuple(
            name for name, flag in zip(PARAMETERS, res.active_mask, strict=True) if flag
        )
        return Fit(
            Heston(*map(float, res.x)),
            float(np.sqrt(np.mean(res.fun**2))),
            float(np.max(abs(res.fun))),
            condition,
            active,
            int(res.nfev),
            bool(res.success),
        )
