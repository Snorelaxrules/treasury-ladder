"""Tests for ladder.engine. The main one checks a single 1-year bond by hand."""

import pandas as pd
import pytest

from ladder import data
from ladder.clean import clean_curves
from ladder.engine import Order, grow_cash, issue_bond, run_backtest
from ladder.portfolio import Portfolio, year_fraction

T = pd.Timestamp
MATURITIES = list(data.SERIES_MATURITIES.values())  # 1/12 ... 30, like clean_curves


def flat_curves(dates: list[str] | pd.DatetimeIndex, rate: float = 0.04) -> pd.DataFrame:
    """Curves with the same yield at every maturity on every date."""
    index = pd.DatetimeIndex(dates)
    return pd.DataFrame(rate, index=index, columns=MATURITIES, dtype="float64")


class BuyOnce:
    """On the first date, spend all the cash on one bond of `term_years`; then do nothing."""

    def __init__(self, term_years: float) -> None:
        self.term_years = term_years
        self.done = False

    def on_date(
        self, date: pd.Timestamp, curve_row: pd.Series, portfolio: Portfolio
    ) -> list[Order]:
        if self.done:
            return []
        self.done = True
        return [Order(self.term_years, portfolio.cash)]


class DoNothing:
    def on_date(
        self, date: pd.Timestamp, curve_row: pd.Series, portfolio: Portfolio
    ) -> list[Order]:
        return []


# --- The hand-checked case -----------------------------------------------------------


def test_hand_checked_one_year_bond_value_path() -> None:
    # Flat 4% curve. Day 1: spend 100 on a 1-year bond at par (4% coupon, face 100).
    # Coupons of 2 on 2024-07-02 and 2025-01-02; face 100 back on 2025-01-02.
    # Cash earns the 3-month yield, also 4%, compounded twice a year like bond yields.
    dates = ["2024-01-02", "2024-04-02", "2024-07-02", "2024-10-02", "2025-01-02"]

    result = run_backtest(flat_curves(dates), BuyOnce(1.0))

    expected = pd.DataFrame(
        {
            # Bond: full price grows at 2% per half-year, drops by the coupon when paid.
            "bond_value": [100.0, 100 * 1.02**0.5, 100.0, 100 * 1.02**0.5, 0.0],
            # Cash: the first coupon arrives at 6 months and then earns interest.
            "cash": [0.0, 0.0, 2.0, 2 * 1.02**0.5, 2 * 1.02 + 102],
            "coupon_income": [0.0, 0.0, 2.0, 0.0, 2.0],
        },
        index=pd.DatetimeIndex(dates, name="date"),
    )
    pd.testing.assert_frame_equal(result[expected.columns], expected, rtol=1e-12)

    # So the total grows exactly as if all 100 earned 4% the whole time: 100 * 1.02 ** (2t).
    years = [0.0, 0.25, 0.5, 0.75, 1.0]
    assert result["total_value"].tolist() == pytest.approx([100 * 1.02 ** (2 * t) for t in years])
    assert result["total_value"].iloc[-1] == pytest.approx(104.04)


def test_flat_curve_total_value_grows_smoothly_every_day() -> None:
    # Same bond, every calendar day. With one rate everywhere, each day's growth must equal
    # cash growth: no jump on the coupon date, at maturity, or anywhere else.
    dates = pd.date_range("2024-01-02", "2025-01-02", freq="D")

    value = run_backtest(flat_curves(dates), BuyOnce(1.0))["total_value"]

    for previous, today in zip(dates[:-1], dates[1:], strict=True):
        expected_growth = grow_cash(1.0, 0.04, year_fraction(previous, today))
        assert value[today] / value[previous] == pytest.approx(expected_growth, rel=1e-12)


# --- Cash ----------------------------------------------------------------------------


def test_cash_alone_earns_the_three_month_yield() -> None:
    dates = ["2024-01-02", "2024-07-02", "2025-01-02"]

    result = run_backtest(flat_curves(dates), DoNothing())

    assert result["cash"].tolist() == pytest.approx([100.0, 102.0, 104.04])
    assert result["bond_value"].tolist() == [0.0, 0.0, 0.0]


def test_cash_earns_the_rate_known_at_the_start_of_the_period() -> None:
    # The 3-month yield jumps from 4% to 10% on 2024-07-02. The half-year before that
    # earns 4%: using the new 10% would be look-ahead bias.
    curves = pd.concat([flat_curves(["2024-01-02"], 0.04), flat_curves(["2024-07-02"], 0.10)])

    result = run_backtest(curves, DoNothing())

    assert result["cash"].iloc[-1] == pytest.approx(102.0)


# --- Buying ----------------------------------------------------------------------------


def test_a_bill_has_no_coupon_and_costs_less_than_face() -> None:
    bill = issue_bond(Order(0.25, 100.0), T("2024-01-02"), flat_curves(["2024-01-02"]).iloc[0])

    assert bill.coupon_rate == 0.0
    assert bill.maturity_date == T("2024-04-02")
    assert bill.face == pytest.approx(100 * 1.02**0.5)  # 100 buys 100.995 of face


def test_a_bill_repays_its_face_at_maturity() -> None:
    result = run_backtest(flat_curves(["2024-01-02", "2024-04-02"]), BuyOnce(0.25))

    assert result["cash"].iloc[-1] == pytest.approx(100 * 1.02**0.5)
    assert result["coupon_income"].sum() == 0.0


def test_a_note_is_issued_at_par_with_todays_yield_as_its_coupon() -> None:
    curve = flat_curves(["2024-01-02"], 0.045).iloc[0]

    note = issue_bond(Order(5.0, 100.0), T("2024-01-02"), curve)

    assert note.coupon_rate == pytest.approx(0.045)
    assert note.face == pytest.approx(100.0)
    assert note.maturity_date == T("2029-01-02")


@pytest.mark.parametrize("term_years", [0.3, 0.0, -1.0])
def test_order_term_must_be_whole_months(term_years: float) -> None:
    curve = flat_curves(["2024-01-02"]).iloc[0]

    with pytest.raises(ValueError, match="whole number of months"):
        issue_bond(Order(term_years, 100.0), T("2024-01-02"), curve)


def test_ordering_more_than_the_cash_raises() -> None:
    class Overspend:
        def on_date(
            self, date: pd.Timestamp, curve_row: pd.Series, portfolio: Portfolio
        ) -> list[Order]:
            return [Order(1.0, portfolio.cash + 50)]

    with pytest.raises(ValueError, match="only 100"):
        run_backtest(flat_curves(["2024-01-02"]), Overspend())


def test_bond_is_marked_at_its_remaining_maturity_yield() -> None:
    # A steep curve that stays put: 6-month 4%, 1-year 6%. Six months after buying a 6%
    # one-year bond, it is priced at the 6-month yield (rolling down the curve).
    steep = pd.DataFrame(
        {0.25: [0.03, 0.03], 0.5: [0.04, 0.04], 1.0: [0.06, 0.06]},
        index=pd.DatetimeIndex(["2024-01-02", "2024-07-02"]),
    )

    result = run_backtest(steep, BuyOnce(1.0))

    assert result["bond_value"].iloc[-1] == pytest.approx(103 / 1.02)
    assert result["cash"].iloc[-1] == pytest.approx(3.0)  # first 6% coupon on face 100


# --- The engine loop -----------------------------------------------------------------


def test_strategy_sees_each_date_once_with_that_dates_curve() -> None:
    seen = []

    class Recorder:
        def on_date(
            self, date: pd.Timestamp, curve_row: pd.Series, portfolio: Portfolio
        ) -> list[Order]:
            seen.append((date, curve_row[0.25]))
            return []

    curves = pd.concat([flat_curves(["2024-01-02"], 0.04), flat_curves(["2024-01-03"], 0.05)])

    run_backtest(curves, Recorder())

    assert seen == [(T("2024-01-02"), 0.04), (T("2024-01-03"), 0.05)]


def test_record_has_one_row_per_date_and_the_promised_columns() -> None:
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]

    result = run_backtest(flat_curves(dates), DoNothing())

    assert list(result.columns) == ["total_value", "bond_value", "cash", "coupon_income"]
    assert list(result.index) == [T(d) for d in dates]
    assert result.index.name == "date"


def test_unsorted_dates_raise() -> None:
    with pytest.raises(ValueError, match="sorted"):
        run_backtest(flat_curves(["2024-01-03", "2024-01-02"]), DoNothing())


def test_no_dates_raise() -> None:
    with pytest.raises(ValueError, match="no dates"):
        run_backtest(flat_curves([]), DoNothing())


# --- Real data (skipped if you haven't downloaded it) ---------------------------------


@pytest.mark.skipif(
    not (data.RAW_DIR / data.RAW_FILENAME).exists(), reason="no data/raw/fredgraph.csv yet"
)
def test_real_data_five_year_bond_through_2024() -> None:
    curves = clean_curves(data.load_curves()).loc["2024"]

    result = run_backtest(curves, BuyOnce(5.0))

    assert not result.isna().any().any()
    assert result["coupon_income"].gt(0).sum() == 1  # one coupon in 2024, six months in
    assert 90 < result["total_value"].iloc[-1] < 110
