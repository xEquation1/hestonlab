import json
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def test_all_workspaces():
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "dashboard.py"), default_timeout=30
    ).run()
    assert not app.exception and not app.error
    assert len(app.metric) == 4
    for page in ["American exercise", "BTC calibration", "Hedging"]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception and not app.error
        assert len(app.metric) >= 3
        if page == "BTC calibration":
            app.button[0].click().run()
            assert not app.exception and not app.error
        if page == "Hedging":
            report = json.loads(
                (Path(__file__).resolve().parents[1] / "reports" / "hedges.json").read_text()
            )
            for cost in (5, 20, 0):
                app.main.radio[0].set_value(cost).run()
                assert not app.exception and not app.error
                expected = {
                    row["strategy"]: row["sd"]
                    for row in report["rows"]
                    if row["bps"] == cost and row["periods"] == max(report["schedules"])
                }
                bs, mv = expected["Black-Scholes"], expected["Minimum variance"]
                assert [m.value for m in app.metric] == [
                    f"{bs:.3f}",
                    f"{mv:.3f}",
                    f"{1 - mv / bs:.1%}",
                ]
