# hestonlab

Create a virtual environment. Run `python -m pip install -e ".[dev]"` and
`python -m pytest` from this directory.

```python
from hestonlab import Option, bs_price, bs_greeks, implied_vol

c = Option(spot=100, strike=100, t=1, rate=0.05)
price = bs_price(c, 0.2)
print(price, bs_greeks(c, 0.2), implied_vol(c, price))
```

Times in years, rates and volatilities in decimals. Rates compound continuously.
Theta measures one year's calendar time, vega and rho use a unit change.

For Heston, pass `Heston(v0, kappa, theta, xi, rho)` to
`quad_price(c, p)` or `cos_price(c, p)`. The characteristic function uses
log returns relative to the forward. An optional independent check is in
`scripts/benchmark_ql.py` (requires QuantLib).

`hestonlab.monte_carlo.mc_price(c, p, scheme="qe")` returns a price and a
standard error. Choose `"euler"` for full truncation. Install `.[plots]`
and run `python scripts/convergence.py` to regenerate the figure and CSV.
The interval covers sampling error only. Time discretization can still cause bias.

![Monte Carlo convergence](reports/convergence.png)

Use `hestonlab.pde.pde_price(c, p, Grid(ns=160, nv=64, nt=100))` for
Craig–Sneyd finite differences. Import `Grid` from the same module.
Refine the space, time and far boundaries before trusting tail prices.

`hestonlab.american.lsm_price(c, p)` prices an exercise policy on independent
paths. Compare with `pde_price(c, p, american=True)` for continuous exercise.
The regression, path scheme and exercise schedule introduce separate errors.

Run `python scripts/calibrate.py` after installing the plots extra. This fits a
noisy synthetic surface and a frozen Deribit BTC chain offline. See
[data notes](data/README.md) for acquisition and quote selection.
Compare the full fit with `omit_front` in `reports/calibration.json` before
interpreting speed of mean reversion or vol of variance.

![BTC mark and fitted smiles](reports/btc.png)

Run `python scripts/hedge.py` for a paired, risk-neutral hedging experiment.
Each strategy starts with the same premium, reinvests dividends and pays
one-way proportional costs at entry, rebalance and unwind. Each hedge
uses current state information. The BS benchmark freezes its initial IV.

![Hedging with transaction costs](reports/hedges.png)
