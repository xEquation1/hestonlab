"""Capture a fresh public snapshot to a new path, preserving the reference chain."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

from hestonlab.deribit import URL, parse_book


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    path = parser.parse_args().destination
    request = Request(URL, headers={"User-Agent": "hestonlab/public-research"})
    with urlopen(request, timeout=30) as response:
        data = response.read()
    asof, points = parse_book(json.loads(data))
    with path.open("xb") as file:
        file.write(data)
    print(asof.isoformat(), len(points), "selected marks", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
