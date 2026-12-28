"""Local dashboard. Run streamlit run dashboard.py from the repository root."""

import json
from dataclasses import asdict
from math import sqrt
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.integrate import IntegrationWarning

from hestonlab import Heston, Option, bs_greeks, cos_price, implied_vol, quad_price
from hestonlab.american import lsm_price
from hestonlab.calibration import Surface
from hestonlab.deribit import read_book
from hestonlab.fourier import cos_puts, integrated_variance
from hestonlab.monte_carlo import mc_price
from hestonlab.pde import Grid, pde_price, solve

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
BLUE = "#176d9c"
ORANGE = "#cf563a"
TEAL = "#008371"
st.set_page_config(page_title="hestonlab  /  Volatility research", layout="wide")


def header(group: str, title: str, detail: str) -> None:
    st.caption(group.upper())
    st.title(title)
    st.write(detail)


def metrics(*items: tuple[str, str]) -> None:
    for col, (title, value) in zip(st.columns(len(items)), items, strict=True):
        col.metric(title, value, border=True)


def settings(american: bool) -> tuple[Option, Heston]:
    st.sidebar.divider()
    with st.sidebar:
        kind = st.radio("Payoff", ["Call", "Put"], index=int(american), horizontal=True)
        one, two = st.columns(2)
        spot = one.number_input("Spot", 50.0, 150.0, 100.0, step=1.0)
        strike = two.number_input("Strike", 60.0, 150.0, 100.0, step=1.0)
        t = st.slider("Maturity in days", 7, 730, 365)
        r = one.number_input("Rate (%)", -3.0, 15.0, 6.0 if american else 3.0, 0.25)
        q = two.number_input("Yield (%)", 0.0, 15.0, 0.0, 0.25)
        st.subheader("Variance process")
        initial = st.slider("Initial volatility (%)", 10, 60, 20)
        long = st.slider("Long-run volatility (%)", 10, 60, 20)
        kappa = st.slider("Mean reversion κ", 0.5, 6.0, 2.0, 0.1)
        xi = st.slider("Vol of variance ξ", 0.05, 0.95, 0.45, 0.05)
        rho = st.slider("Correlation ρ", -0.9, 0.9, -0.6, 0.05)
        p = Heston((initial / 100) ** 2, kappa, (long / 100) ** 2, xi, rho)
        status = "attainable" if p.feller_margin < 0 else "unattainable from above"
        st.caption(f"Feller margin {p.feller_margin:+.4f} · Zero variance is {status}.")
    return Option(
        spot, strike, t / 365, r / 100, q / 100, "call" if kind == "Call" else "put"
    ), p


@st.cache_data(show_spinner=False, max_entries=30)
def european_results(c: Option, p: Heston) -> tuple:
    ref = quad_price(c, p)
    rows = []
    for name, value, se in [
        ("Quadrature", ref, None),
        ("COS", cos_price(c, p), None),
        ("Craig–Sneyd", pde_price(c, p), None),
    ]:
        rows.append([name, value, value - ref, se])
    for scheme, label in [("euler", "Full truncation"), ("qe", "QE-M")]:
        estimate = mc_price(c, p, paths=16384, steps=96, seed=104, scheme=scheme)
        rows.append([label, estimate.price, estimate.price - ref, estimate.stderr])
    return ref, pd.DataFrame(rows, columns=["Engine", "Price", "Gap", "Std. error"])


def european(c: Option, p: Heston) -> None:
    header(
        "Model laboratory",
        "European pricing",
        "Compare independent numerical inversions, a spot–variance grid and simulated paths.",
    )
    with st.spinner("Pricing the contract…"):
        ref, table = european_results(c, p)
    iv = implied_vol(c, ref)
    metrics(
        ("Option value", f"{ref:,.4f}"),
        ("Black implied vol", f"{iv:.2%}" if iv > 0 else "At bound"),
        ("Forward", f"{c.forward:,.2f}"),
        ("Feller margin", f"{p.feller_margin:+.4f}"),
    )
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.subheader("Price comparison")
        st.dataframe(
            table.assign(
                **{
                    "Std. error": table["Std. error"].map(
                        lambda x: "—" if pd.isna(x) else f"{x:.5f}"
                    ),
                    "Gap": table["Gap"].map(lambda x: "ref" if x == 0 else f"{x:+.3g}"),
                    "Price": table["Price"].map(lambda x: f"{x:.5f}"),
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Gap from quadrature in price units. Simulation uses 16,384 paths and 96 steps. Standard errors exclude bias."
        )
    with right:
        st.subheader("Implied volatility smile")
        span = min(0.45, 1.7 * sqrt(integrated_variance(c.t, p)))
        k = np.exp(np.linspace(-span, span, 39))
        puts = cos_puts(k, c.t, p, terms=2048)
        rows = [
            (c.forward * strike, 100 * implied_vol(Option(1.0, strike, c.t, kind="put"), price))
            for strike, price in zip(k, puts, strict=True)
            if max(0.0, strike - 1) < price < strike
        ]
        chart = (
            alt.Chart(pd.DataFrame(rows, columns=["Strike", "IV (%)"]))
            .mark_line(color=TEAL, strokeWidth=3)
            .encode(
                x=alt.X("Strike:Q", scale=alt.Scale(zero=False)),
                y=alt.Y("IV (%):Q", scale=alt.Scale(zero=False)),
                tooltip=["Strike", "IV (%)"],
            )
        )
        st.altair_chart(chart.properties(height=230), width="stretch")
        st.caption("COS strike sweep at the selected expiry. At-bound quotes are omitted.")
    if iv > 0:
        with st.expander("Black–Scholes sensitivities at this IV"):
            g = bs_greeks(c, iv)
            st.table(
                pd.DataFrame(
                    [
                        {
                            "Delta": g.delta,
                            "Gamma": g.gamma,
                            "Vega / point": g.vega / 100,
                            "Theta / day": g.theta / 365,
                            "Rho / point": g.rho / 100,
                        }
                    ]
                )
            )
            st.caption("Volatility is held fixed when differentiating.")
    with st.expander("Inspect convergence in the saved benchmark"):
        st.image(str(REPORTS / "convergence.png"))
        st.caption(
            "Fixed experiment from scripts/convergence.py. Sidebar controls affect the live prices above."
        )


@st.cache_data(show_spinner=False, max_entries=16)
def american_results(c: Option, p: Heston, n: int) -> tuple:
    sol = solve(c, p, Grid(), american=True)
    estimate = lsm_price(c, p, train=15000, paths=20000, steps=n, seed=42)
    return quad_price(c, p), sol, estimate


def early(c: Option, p: Heston) -> None:
    header(
        "Optimal stopping",
        "American exercise",
        "Compare continuous exercise with a policy trained on 15,000 paths and evaluated on 20,000 new paths.",
    )
    n = st.select_slider("Exercise intervals", options=[12, 25, 50, 100], value=50)
    with st.spinner("Solving the obstacle problem and learning a policy…"):
        ref, sol, est = american_results(c, p, n)
    price = sol.at(c.spot, p.v0)
    metrics(
        ("European", f"{ref:.4f}"),
        ("American PDE", f"{price:.4f}"),
        ("Policy value", f"{est.price:.4f}"),
        ("Exercise premium · PDE", f"{price - ref:.4f}"),
    )
    st.caption(
        f"Policy sampling SE {est.stderr:.4f}. Exercise grid and regression error are additional. The PDE uses continuous exercise."
    )
    st.subheader("Exercise now or keep the option?")
    spots = np.linspace(0.55 * c.strike, 1.45 * c.strike, 151)
    chart = pd.DataFrame(
        {
            "Spot": spots,
            "PDE value": [sol.at(s, p.v0) for s in spots],
            "Exercise payoff": np.maximum(c.sign * (spots - c.strike), 0.0),
        }
    )
    st.line_chart(
        chart, x="Spot", y=["PDE value", "Exercise payoff"], color=[BLUE, ORANGE], height=300
    )
    st.caption(
        "Where the curves meet at a positive payoff, immediate exercise is optimal to grid precision."
    )


def calibration() -> None:
    report = json.loads((REPORTS / "calibration.json").read_text())
    b = report["btc"]
    header(
        "Recorded experiment",
        "BTC volatility surface",
        f"Deribit · {b['asof_utc']} · {b['n']} filtered marks across {b['expiries']} expiries",
    )
    best, stress = b["best"], b["omit_front"]
    metrics(
        ("IV RMSE · points", f"{100 * best['rmse']:.3f}"),
        ("Largest miss · points", f"{100 * best['max_error']:.3f}"),
        ("Omitted expiry RMSE", f"{100 * stress['omitted_rmse']:.3f} pt"),
    )
    data = pd.read_csv(REPORTS / "btc.csv")
    data["Expiry"] = data.name.str.split("-").str[1]
    expiry = st.radio("Inspect expiry", data.Expiry.unique().tolist(), horizontal=True)
    points = data[data.Expiry == expiry].copy()
    points["Fitted IV (%)"] = 100 * points.fitted_iv
    points["Mark IV (%)"] = 100 * points.observed_iv
    axis = alt.Chart(points).encode(
        x=alt.X("log_strike_forward:Q", title="log(K/F)"),
        tooltip=["name", "Mark IV (%)", "Fitted IV (%)"],
    )
    marks = axis.mark_point(color=BLUE, filled=True, size=64).encode(
        y=alt.Y("Mark IV (%):Q", title="Implied volatility (%)", scale=alt.Scale(zero=False))
    )
    curve = axis.mark_line(color=ORANGE, strokeWidth=3).encode(
        y=alt.Y("Fitted IV (%):Q", scale=alt.Scale(zero=False))
    )
    st.altair_chart((curve + marks).properties(height=270), width="stretch")
    st.caption(
        "Blue dots are exchange marks. The orange line connects fitted values at those strikes."
    )
    st.subheader("How stable are the parameters?")
    st.dataframe(
        pd.DataFrame(
            [best["params"], stress["best"]["params"]], index=["All expiries", "Drop shortest"]
        ),
        width="stretch",
    )
    st.write(
        "The front expiry strongly influences mean reversion and volatility of variance. This fit uses exchange marks with equal weights."
    )
    st.download_button(
        "Download selected quotes and fitted IVs",
        (REPORTS / "btc.csv").read_bytes(),
        "btc.csv",
        "text/csv",
    )
    with st.expander("Synthetic recovery"):
        s = report["synthetic"]
        st.table(pd.DataFrame([s["truth"], s["best"]["params"]], index=["Known", "Recovered"]))
    if st.button("Refit all saved marks from the first starting point"):
        with st.spinner("Fitting the frozen snapshot…"):
            _, quotes = read_book(ROOT / "data" / "deribit_btc.json")
            fit = Surface(quotes).fit(Heston(**b["runs"][0]["start"]))
            st.json(
                {
                    "parameters": asdict(fit.params),
                    "iv_rmse": fit.rmse,
                    "converged": fit.success,
                }
            )


def hedging() -> None:
    data = json.loads((REPORTS / "hedges.json").read_text())
    header(
        "Recorded experiment",
        "Discrete hedging",
        "Same short call, same risk-neutral paths. Compare the frozen-IV hedge with a hedge that observes variance.",
    )
    cost = st.radio("One-way trading cost (basis points)", [0, 5, 20], index=1, horizontal=True)
    frame = pd.DataFrame([r for r in data["rows"] if r["bps"] == cost])
    summary = frame[frame.periods == max(data["schedules"])].set_index("strategy")
    a, b = summary.loc["Black-Scholes"], summary.loc["Minimum variance"]
    metrics(
        ("BS · P&L SD", f"{a.sd:.3f}"),
        ("Minimum variance · SD", f"{b.sd:.3f}"),
        ("SD reduction", f"{1 - b.sd / a.sd:.1%}"),
    )
    st.caption(
        f"Metrics use {int(a.periods)} holding periods, {data['paths']:,} paths and an inception IV of {data['bs_iv']:.2%}."
    )
    for col, (key, title) in zip(
        st.columns(2), [("sd", "P&L standard deviation"), ("mean", "Mean net P&L")], strict=True
    ):
        col.subheader(title)
        chart = (
            alt.Chart(frame)
            .mark_line(point=True, strokeWidth=3)
            .encode(
                x=alt.X(
                    "periods:Q",
                    title="Holding periods",
                    axis=alt.Axis(values=data["schedules"]),
                    scale=alt.Scale(zero=False),
                ),
                y=alt.Y(key + ":Q", title=title, scale=alt.Scale(zero=False)),
                color=alt.Color(
                    "strategy:N",
                    legend=alt.Legend(orient="bottom", title=None),
                    scale=alt.Scale(range=[ORANGE, BLUE]),
                ),
                tooltip=["strategy", "periods", key, "turnover"],
            )
        )
        col.altair_chart(chart.properties(height=295), width="stretch")
    st.dataframe(
        frame.drop(columns="bps").style.format(precision=4), hide_index=True, width="stretch"
    )
    st.caption(
        "q05 is the fifth percentile of discounted net P&L. This simulation assumes known model parameters and observable variance."
    )


st.sidebar.title("hestonlab")
page = st.sidebar.radio(
    "Workspace",
    ["European pricing", "American exercise", "BTC calibration", "Hedging"],
    label_visibility="collapsed",
)
try:
    if page == "European pricing":
        european(*settings(False))
    elif page == "American exercise":
        early(*settings(True))
    elif page == "BTC calibration":
        calibration()
    else:
        hedging()
except (ValueError, ArithmeticError, IntegrationWarning) as exc:
    st.error(
        f"Numerical check failed. {exc} Try a less extreme input or refine the grid in Python."
    )
