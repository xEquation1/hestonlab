"""Contracts are immutable to keep repricing experiments independent."""

from dataclasses import dataclass
from math import exp, isfinite
from typing import Literal

Kind = Literal["call", "put"]


@dataclass(frozen=True, slots=True)
class Option:
    spot: float
    strike: float
    t: float
    rate: float = 0.0
    dividend: float = 0.0
    kind: Kind = "call"

    def __post_init__(self) -> None:
        if not all(map(isfinite, (self.spot, self.strike, self.t, self.rate, self.dividend))):
            raise ValueError("Non-finite input")
        if self.spot <= 0 or self.strike <= 0 or self.t < 0:
            raise ValueError("Require positive spot and strike and nonnegative time")
        if self.kind not in ("call", "put"):
            raise ValueError("Expected call or put")

    @property
    def sign(self) -> int:
        return 1 if self.kind == "call" else -1

    @property
    def forward(self) -> float:
        return self.spot * exp((self.rate - self.dividend) * self.t)

    @property
    def discount(self) -> float:
        return exp(-self.rate * self.t)

    @property
    def intrinsic(self) -> float:
        return max(self.sign * (self.spot - self.strike), 0.0)


@dataclass(frozen=True, slots=True)
class Heston:
    """Risk-neutral parameters. v0 and theta are variances, xi is vol of variance."""

    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def __post_init__(self) -> None:
        if not all(map(isfinite, (self.v0, self.kappa, self.theta, self.xi, self.rho))):
            raise ValueError("Non-finite parameter")
        if min(self.v0, self.xi) < 0 or min(self.kappa, self.theta) <= 0 or abs(self.rho) > 1:
            raise ValueError("Require v0,xi >= 0, kappa,theta > 0 and |rho| <= 1")

    @property
    def feller_margin(self) -> float:
        return 2 * self.kappa * self.theta - self.xi**2
