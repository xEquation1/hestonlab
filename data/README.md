# Frozen BTC option chain

`deribit_btc.json` contains the original, unmodified mainnet JSON response from
[Deribit's public book summary](https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency=BTC&kind=option).
Use `sha256sum -c data/deribit_btc.sha256` from the repository root.
Server response time (`usOut`, microseconds since epoch) defines the valuation
instant. Records within this response need not be perfectly simultaneous.

Use the exchange's **mark_iv / 100** and each contract's **underlying_price** as
the expiry forward. Fit in forward units using log(K/F), ACT/365 and 08:00 UTC
expiry. No inversion of BTC-denominated premium amounts is performed.
See [inverse options](https://support.deribit.com/hc/en-us/articles/31424939096093-Inverse-Options)
and [collection guidance](https://docs.deribit.com/articles/options-data-collection-best-practices).

Filters in `hestonlab.deribit` keep BTC calls at or above the forward and puts
below, expiries from 21 to 365 days, finite positive mark IV, forward, open
interest and both sides of a non-crossed market. Require |log(K/F)| at most
min(0.32, 1.65 × mark IV × √T) and at least six surviving contracts per expiry.
These decisions exclude the shortest tenors, extreme wings and sparse expiries.
The resulting fit represents this subset. Wide spreads can survive. Marks
are model-influenced exchange estimates, not guaranteed executable prices.

To run a separate capture without changing the benchmark, use
`python scripts/fetch_deribit.py fresh.json` and
`python scripts/calibrate.py --snapshot fresh.json --out fresh-results`.
The data remains subject to the provider's terms.
