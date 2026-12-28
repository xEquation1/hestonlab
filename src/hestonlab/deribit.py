"""Offline reader for a Deribit mainnet book summary. No private endpoints."""

import json
import re
from collections import Counter
from datetime import UTC, datetime
from math import isfinite, log, sqrt
from pathlib import Path
from typing import Any

from .calibration import Quote

URL = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency=BTC&kind=option"
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def parse_book(book: dict[str, Any]) -> tuple[datetime, list[Quote]]:
    if book.get("testnet") is not False or "result" not in book:
        raise ValueError("Expected a mainnet result")
    asof = datetime.fromtimestamp(book["usOut"] / 1e6, UTC)
    rows = []
    for r in book["result"]:
        name = r["instrument_name"]
        match = re.fullmatch(
            r"BTC-(\d{1,2})([A-Z]{3})(\d{2})-([0-9]+(?:\.[0-9]+)?)-([CP])", name
        )
        if not match:
            continue
        day, mon, year, strike, kind = match.groups()
        expiry = datetime(2000 + int(year), MONTHS.index(mon) + 1, int(day), 8, tzinfo=UTC)
        days = (expiry - asof).total_seconds() / 86400
        if not 21 <= days <= 365:
            continue
        fields = ("mark_iv", "underlying_price", "bid_price", "ask_price", "open_interest")
        if not all(isfinite(r.get(k) or 0.0) and (r.get(k) or 0.0) > 0 for k in fields):
            continue
        if r["ask_price"] < r["bid_price"]:
            continue
        t = days / 365
        x = log(float(strike) / r["underlying_price"])
        iv = r["mark_iv"] / 100
        if (kind == "C") != (x >= 0) or abs(x) > min(0.32, 1.65 * iv * sqrt(t)):
            continue
        rows.append(Quote(t, x, iv, name))
    counts = Counter(q.t for q in rows)
    usable = sorted((q for q in rows if counts[q.t] >= 6), key=lambda q: (q.t, q.x))
    if not usable:
        raise ValueError("No usable BTC expiries in snapshot")
    return asof, usable


def read_book(path: Path) -> tuple[datetime, list[Quote]]:
    return parse_book(json.loads(path.read_bytes()))
