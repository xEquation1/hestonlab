"""A compact cross-method ledger for the README. Fail on material disagreement."""

import json
from dataclasses import asdict

from figures import REPORTS

from hestonlab import Heston, Option, cos_price, quad_price
from hestonlab.american import lsm_price
from hestonlab.monte_carlo import mc_price
from hestonlab.pde import Grid, pde_price


def main() -> None:
    c = Option(100, 100, 1, 0.03, 0.01)
    p = Heston(0.04, 1.8, 0.04, 0.55, -0.65)
    grid = Grid()
    exact = quad_price(c, p)
    mc_settings = {"steps": 96, "paths": 65536, "seed": 334}
    entries = []

    def add(name: str, price: float, limit: float, se: float | None = None) -> None:
        if not abs(price - exact) <= limit:
            raise ArithmeticError(f"{name} price outside tolerance")
        entries.append(dict(name=name, price=price, error=price - exact, limit=limit, se=se))

    add("Lewis quadrature", exact, 0.0)
    add("COS", cos_price(c, p), 2e-6)
    add("Craig–Sneyd", pde_price(c, p, grid), 0.012)
    for scheme, name, bias in [
        ("euler", "Full truncation Euler", 0.12),
        ("qe", "Andersen QE-M", 0.04),
    ]:
        est = mc_price(c, p, scheme=scheme, **mc_settings)
        add(name, est.price, 4 * est.stderr + bias, est.stderr)
    put = Option(100, 100, 1, 0.06, kind="put")
    model = Heston(0.04, 2, 0.04, 0.45, -0.6)
    settings = {"seed": 42, "steps": 50, "train": 20000, "paths": 30000}
    policy = lsm_price(put, model, **settings)
    continuous = pde_price(put, model, american=True)
    limit = 3 * policy.stderr + 0.10
    if abs(continuous - policy.price) > limit:
        raise ArithmeticError("Policy price outside tolerance")
    record = {
        "contract": asdict(c),
        "model": asdict(p),
        "grid": asdict(grid),
        "mc": mc_settings,
        "european": entries,
        "american": {
            "contract": asdict(put),
            "model": asdict(model),
            "settings": settings,
            "policy": asdict(policy),
            "pde": continuous,
            "limit": limit,
            "european": quad_price(put, model),
        },
    }
    (REPORTS / "pricing.json").write_text(json.dumps(record, indent=2) + "\n")
    print("Pricing ledger passed")


if __name__ == "__main__":
    main()
