"""Run synthetic recovery, then fit and stress-test a frozen BTC mark surface."""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from figures import BLUE, INK, ORANGE, REPORTS, ROOT, TEAL, style

from hestonlab import Heston, Option, implied_vol, quad_price
from hestonlab.calibration import Fit, Quote, Surface, synthetic
from hestonlab.deribit import URL, read_book

TRUTH = Heston(0.04, 1.6, 0.06, 0.36, -0.65)
START = Heston(0.06, 1, 0.04, 0.55, -0.4)
BTC_STARTS = [
    Heston(0.35, 2, 0.3, 1, -0.4),
    Heston(0.25, 6, 0.5, 2.0, -0.65),
    Heston(0.5, 0.5, 0.2, 0.6, -0.1),
]
SNAPSHOT = ROOT / "data" / "deribit_btc.json"


def best_fit(surface: Surface, starts: list[Heston]) -> tuple[Fit, list[dict]]:
    runs = [surface.fit(p) for p in starts]
    best = min((r for r in runs if r.success), key=lambda fit: fit.rmse)
    return best, [{"start": asdict(s), **asdict(r)} for s, r in zip(starts, runs, strict=True)]


def save_rows(path: Path, quotes: list[Quote], fit: Fit) -> None:
    pred = Surface(quotes).predict(fit.params)
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", "years", "log_strike_forward", "observed_iv", "fitted_iv", "error"])
        for q, iv in zip(quotes, pred, strict=True):
            w.writerow([q.name, q.t, q.x, q.iv, iv, iv - q.iv])


def plot(path: Path, quotes: list[Quote], model: Heston) -> None:
    style()
    surface = Surface(quotes)
    pred = surface.predict(model)
    x = np.log(surface.k)
    n = len(surface.slices)
    fig, axes = plt.subplots(
        (n + 3) // 3, 3, figsize=(12, 3.5 * ((n + 3) // 3)), layout="constrained", squeeze=False
    )
    for i, (t, idx) in enumerate(surface.slices):
        ax = axes.flat[i]
        ax.scatter(x[idx], 100 * surface.iv[idx], c=BLUE, s=19, label="Deribit mark", zorder=3)
        ax.plot(x[idx], 100 * pred[idx], color=ORANGE, lw=2, label="Heston")
        ax.set(
            title=quotes[idx[0]].name.split("-")[1] + f"   /   {t * 365:.1f} days",
            xlabel="log(K/F)",
            ylabel="Implied volatility (%)",
        )
        if i == 0:
            ax.legend()
    ax = axes.flat[n]
    ax.axhline(0, c=INK, lw=1)
    for j, (_t, idx) in enumerate(surface.slices):
        ax.scatter(
            np.full(len(idx), j), 100 * (pred[idx] - surface.iv[idx]), s=15, alpha=0.65, c=TEAL
        )
    ax.set_xticks(range(n), [f"{365 * t:.0f}" for t, _ in surface.slices])
    ax.set(title="Model minus mark", xlabel="Days to expiry", ylabel="Volatility points")
    for empty in list(axes.flat)[n + 1 :]:
        empty.set_visible(False)
    fig.savefig(path, dpi=165, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--out", type=Path, default=REPORTS)
    args = parser.parse_args()
    if (
        args.snapshot.resolve() != SNAPSHOT.resolve()
        and args.out.resolve() == REPORTS.resolve()
    ):
        parser.error("Use --out with a fresh snapshot to preserve the reference results")
    args.out.mkdir(parents=True, exist_ok=True)
    noisy = synthetic(TRUTH, noise=0.001, seed=7)
    recovery, runs = best_fit(Surface(noisy), [START])
    save_rows(args.out / "synthetic.csv", noisy, recovery)
    result = {
        "synthetic": {
            "truth": asdict(TRUTH),
            "noise_sd": 0.001,
            "seed": 7,
            "n": len(noisy),
            "runs": runs,
            "best": asdict(recovery),
        }
    }

    asof, quotes = read_book(args.snapshot)
    surface = Surface(quotes)
    fit, runs = best_fit(surface, BTC_STARTS)
    pred = surface.predict(fit.params)
    # Independent quadrature reprice across every used strike.
    checked = []
    for q in quotes:
        c = Option(1.0, float(np.exp(q.x)), q.t, kind="call" if q.x >= 0 else "put")
        checked.append(implied_vol(c, quad_price(c, fit.params)))
    worst = float(np.max(abs(pred - checked)))
    if worst > 1e-5:
        raise ArithmeticError(f"COS versus quadrature IV discrepancy {worst}")
    short = surface.t == min(surface.t)
    reduced = [q for q in quotes if q.t > min(surface.t)]
    stress, stress_runs = best_fit(Surface(reduced), [BTC_STARTS[0], fit.params])
    extrapolated = surface.predict(stress.params)
    result["btc"] = {
        "asof_utc": asof.isoformat(),
        "source": URL,
        "sha256": hashlib.sha256(args.snapshot.read_bytes()).hexdigest(),
        "raw": len(json.loads(args.snapshot.read_bytes())["result"]),
        "n": len(quotes),
        "expiries": len(surface.slices),
        "days": [t * 365 for t, _ in surface.slices],
        "runs": runs,
        "best": asdict(fit),
        "max_quad_iv_gap": worst,
        "omit_front": {
            "n": len(reduced),
            "best": asdict(stress),
            "runs": stress_runs,
            "omitted_rmse": float(
                np.sqrt(np.mean((extrapolated[short] - surface.iv[short]) ** 2))
            ),
        },
    }
    save_rows(args.out / "btc.csv", quotes, fit)
    plot(args.out / "btc.png", quotes, fit.params)
    (args.out / "calibration.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("Synthetic", recovery)
    print("BTC", fit, "max IV gap", worst)
    print("Excluding first expiry", stress)


if __name__ == "__main__":
    main()
