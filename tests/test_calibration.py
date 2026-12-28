import json
from dataclasses import astuple
from datetime import UTC, datetime
from hashlib import sha256
from math import exp, log
from pathlib import Path

import numpy as np
import pytest

from hestonlab import Heston, Option, implied_vol, quad_price
from hestonlab.calibration import Surface, synthetic
from hestonlab.deribit import parse_book, read_book

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "data" / "deribit_btc.json"


def test_noisy_recovery():
    truth = Heston(0.04, 1.6, 0.06, 0.36, -0.65)
    surface = Surface(synthetic(truth, noise=0.001, seed=7))
    result = surface.fit(Heston(0.06, 1, 0.04, 0.55, -0.4))
    assert result.success and result.rmse < 0.0012
    np.testing.assert_allclose(astuple(result.params), astuple(truth), rtol=0.05)


def test_book_provenance_and_units():
    expected = (BOOK.with_suffix(".sha256")).read_text().split()[0]
    assert sha256(BOOK.read_bytes()).hexdigest() == expected
    asof, q = read_book(BOOK)
    assert len(q) == 123 and len({r.t for r in q}) == 5
    raw = json.loads(BOOK.read_bytes())
    row = next(r for r in raw["result"] if r["instrument_name"] == q[0].name)
    assert q[0].t == pytest.approx(
        (datetime(2027, 1, 29, 8, tzinfo=UTC) - asof).total_seconds() / 31536000
    )
    assert q[0].x == pytest.approx(
        log(float(q[0].name.split("-")[2]) / row["underlying_price"])
    )
    assert q[0].iv == row["mark_iv"] / 100
    with pytest.raises(ValueError):
        parse_book(dict(raw, testnet=True))
    with pytest.raises(ValueError):
        parse_book(dict(raw, result=[]))


def test_frozen_btc_refit_and_scalar_repricing():
    _, q = read_book(BOOK)
    surface = Surface(q)
    fit = surface.fit(Heston(0.35, 2, 0.3, 1, -0.4))
    assert fit.success and fit.rmse < 0.006
    stored = json.loads((ROOT / "reports" / "calibration.json").read_text())["btc"]
    assert fit.rmse == pytest.approx(stored["best"]["rmse"], abs=1e-7)
    pred = surface.predict(fit.params)
    for i in range(0, len(q), 13):
        row = q[i]
        c = Option(1.0, exp(row.x), row.t, kind="call" if row.x >= 0 else "put")
        assert pred[i] == pytest.approx(implied_vol(c, quad_price(c, fit.params)), abs=1e-6)
