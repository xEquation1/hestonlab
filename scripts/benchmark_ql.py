"""Optional independent oracle. Run with QuantLib installed."""

import QuantLib as ql

from hestonlab import Heston, Option, cos_price, quad_price


def main() -> None:
    day = ql.Date(1, 1, 2025)
    ql.Settings.instance().evaluationDate = day
    c = Option(100, 100, 1, 0.05)
    p = Heston(0.04, 2, 0.04, 0.3, -0.7)

    def curve(rate: float) -> ql.YieldTermStructureHandle:
        return ql.YieldTermStructureHandle(ql.FlatForward(day, rate, ql.Actual365Fixed()))

    process = ql.HestonProcess(
        curve(c.rate),
        curve(c.dividend),
        ql.QuoteHandle(ql.SimpleQuote(c.spot)),
        p.v0,
        p.kappa,
        p.theta,
        p.xi,
        p.rho,
    )
    vanilla = ql.VanillaOption(
        ql.PlainVanillaPayoff(ql.Option.Call, c.strike), ql.EuropeanExercise(day + 365)
    )
    vanilla.setPricingEngine(ql.AnalyticHestonEngine(ql.HestonModel(process), 144))
    print("QuantLib", ql.__version__, vanilla.NPV())
    for method in (quad_price, cos_price):
        value = method(c, p)
        print(method.__name__, value)
        assert abs(value - vanilla.NPV()) < 1e-9


if __name__ == "__main__":
    main()
