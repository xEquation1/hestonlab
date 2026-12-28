"""Small, independently testable numerical methods for vanilla options."""

from .black import Greeks, bs_greeks, bs_price, implied_vol
from .core import Option

__all__ = ["Greeks", "Option", "bs_greeks", "bs_price", "implied_vol"]
