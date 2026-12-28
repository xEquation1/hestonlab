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
