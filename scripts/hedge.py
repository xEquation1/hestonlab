"""Compare turnover, risk and cost using paired Heston paths."""

import json
from dataclasses import asdict

import matplotlib.pyplot as plt
import numpy as np
from figures import BLUE, ORANGE, REPORTS, save, style

from hestonlab import Heston, Option, implied_vol, quad_price
from hestonlab.hedging import compare_hedges
from hestonlab.pde import Grid


def main() -> None:
    c = Option(100, 100, 0.5, 0.03)
    p = Heston(0.04, 2.0, 0.04, 0.5, -0.75)
    grid = Grid(192, 80, 192, s_max=6.0, v_max=1.6)
    settings = {"paths": 8192, "schedules": (4, 12, 24, 48), "seed": 731}
    premium = quad_price(c, p)
    results = compare_hedges(c, p, grid=grid, **settings)
    rows = []
    style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    for name, color in zip(results[4], [ORANGE, BLUE], strict=True):
        picks = []
        for n, group in results.items():
            h = group[name]
            for cost in (0, 5, 20):
                pnl = h.net(cost)
                row = {
                    "periods": n,
                    "strategy": name,
                    "bps": cost,
                    "mean": float(pnl.mean()),
                    "sd": float(pnl.std(ddof=1)),
                    "rmse": float(np.sqrt(np.mean(pnl**2))),
                    "q05": float(np.quantile(pnl, 0.05)),
                    "turnover": float(h.turnover.mean()),
                }
                rows.append(row)
                if cost == 5:
                    picks.append(row)
        for ax, key, title in zip(
            axes,
            ["sd", "turnover", "mean"],
            ["P&L standard deviation", "Mean turnover", "Mean net P&L"],
            strict=True,
        ):
            ax.plot(list(results), [r[key] for r in picks], "o-", label=name, color=color, lw=2)
            ax.set_xticks(list(results))
            ax.set(title=title, xlabel="Holding periods")
        print(picks[-1])
    axes[0].legend(loc="upper right")
    save(fig, "hedges")
    report = {
        "contract": asdict(c),
        "params": asdict(p),
        "grid": asdict(grid),
        **settings,
        "premium": premium,
        "bs_iv": implied_vol(c, premium),
        "plot_bps": 5,
        "rows": rows,
    }
    (REPORTS / "hedges.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
