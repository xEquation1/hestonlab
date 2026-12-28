"""Separate time discretization from path-count uncertainty."""

import csv

import matplotlib.pyplot as plt
import numpy as np
from figures import BLUE, ORANGE, REPORTS, save, style

from hestonlab import Heston, Option, quad_price
from hestonlab.monte_carlo import mc_price


def main() -> None:
    style()
    c = Option(100, 100, 1, 0.03, 0.01)
    p = Heston(0.04, 1.8, 0.04, 0.55, -0.65)
    exact = quad_price(c, p)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    rows = []
    for scheme, label, col in [("euler", "Full truncation", ORANGE), ("qe", "QE-M", BLUE)]:
        for panel in ["steps", "paths"]:
            counts = 2 ** np.arange(2, 9) if panel == "steps" else 2 ** np.arange(10, 17)
            runs = []
            for n in counts:
                steps, paths = (int(n), 65536) if panel == "steps" else (64, int(n))
                est = mc_price(c, p, scheme=scheme, steps=steps, paths=paths, seed=415 + int(n))
                rows.append(
                    [
                        scheme,
                        panel,
                        steps,
                        paths,
                        est.price,
                        est.stderr,
                        exact,
                        est.price - exact,
                    ]
                )
                runs.append(est)
            if panel == "steps":
                left.errorbar(
                    counts,
                    [r.price - exact for r in runs],
                    yerr=[1.96 * r.stderr for r in runs],
                    label=label,
                    color=col,
                    marker="o",
                    capsize=3,
                    lw=1.6,
                )
            else:
                right.loglog(counts, [r.stderr for r in runs], "o-", label=label, color=col)
    with (REPORTS / "convergence.csv").open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            ["scheme", "vary", "steps", "paths", "estimate", "stderr", "quadrature", "error"]
        )
        w.writerows(rows)
    left.axhline(0, c="#607994", ls="--", lw=1)
    left.set_xscale("log", base=2)
    left.set(
        title="Time grid  /  65,536 paths",
        xlabel="Steps per year",
        ylabel="Price minus quadrature  (95% sampling bars)",
    )
    right.plot(
        counts,
        0.13 * np.sqrt(1024 / counts),
        ls="--",
        color="#607994",
        label=r"$N^{-1/2}$ reference",
    )
    right.set(
        title="Sampling  /  64 steps",
        xlabel="Paths including antithetic partners",
        ylabel="Standard error",
    )
    for ax in [left, right]:
        ax.legend()
    save(fig, "convergence")


if __name__ == "__main__":
    main()
