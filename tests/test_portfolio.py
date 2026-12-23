"""Tests for ladder.portfolio: the 30/360 clock, Bond, and Portfolio."""

import pandas as pd
import pytest

from ladder.portfolio import Bond, Portfolio, year_fraction

T = pd.Timestamp


def flat_curve(rate: float) -> pd.Series:
    """One day's yields, the same at every maturity."""
    return pd.Series(rate, index=[0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0], dtype="float64")


def one_year_bond(coupon_rate: float = 0.04) -> Bond:
    """Bought 2024-01-02 at par, face 100; coupons 2024-07-02 and 2025-01-02."""
    return Bond(T("2024-01-02"), T("2025-01-02"), face=100.0, coupon_rate=coupon_rate)


# --- year_fraction (30/360) --------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("2024-01-02", "2025-01-02", 1.0),
        ("2024-01-02", "2024-07-02", 0.5),
        ("2024-01-31", "2024-07-31", 0.5),  # day 31 counts as day 30
        ("2024-02-28", "2024-03-01", 3 / 360),  # February counts as 30 days
        ("2024-07-02", "2024-01-02", -0.5),  # backwards is negative
    ],
)
def test_year_fraction(start: str, end: str, expected: float) -> None:
    assert year_fraction(T(start), T(end)) == pytest.approx(expected)


# --- Bond --------------------------------------------------------------------------


def test_bond_coupon_is_half_the_annual_rate() -> None:
    assert one_year_bond().coupon == pytest.approx(2.0)  # 100 * 4% / 2


@pytest.mark.parametrize(
    ("on", "expected"),
    [
        ("2024-01-02", 2),  # bought today: both payments still to come
        ("2024-07-01", 2),  # the day before the first coupon
        ("2024-07-02", 1),  # first coupon paid today
        ("2025-01-01", 1),
        ("2025-01-02", 0),  # matured
        ("2025-06-01", 0),  # long gone
    ],
)
def test_bond_payments_left(on: str, expected: int) -> None:
    assert one_year_bond().payments_left(T(on)) == expected


def test_bond_market_value_on_a_flat_curve() -> None:
    bond = one_year_bond()

    assert bond.market_value(T("2024-01-02"), flat_curve(0.04)) == pytest.approx(100.0)
    # 3 months later: the full price has grown at the yield, 100 * 1.02 ** 0.5.
    assert bond.market_value(T("2024-04-02"), flat_curve(0.04)) == pytest.approx(100.9950494)


def test_bond_is_priced_off_its_remaining_maturity() -> None:
    # A steep curve: 6-month yield 4%, 1-year yield 6%. A 6% one-year bond with half a
    # year left is priced at the 6-month yield: 103 / 1.02 ("rolling down the curve").
    steep = pd.Series({0.25: 0.03, 0.5: 0.04, 1.0: 0.06})

    value = one_year_bond(coupon_rate=0.06).market_value(T("2024-07-02"), steep)

    assert value == pytest.approx(103 / 1.02)


# --- Portfolio ---------------------------------------------------------------------


def test_buy_moves_cash_into_the_bond() -> None:
    portfolio = Portfolio(cash=100.0)

    portfolio.buy(one_year_bond(), 60.0)

    assert portfolio.cash == pytest.approx(40.0)
    assert portfolio.bonds == [one_year_bond()]


def test_buy_more_than_the_cash_raises() -> None:
    portfolio = Portfolio(cash=100.0)

    with pytest.raises(ValueError, match="only 100"):
        portfolio.buy(one_year_bond(), 150.0)


def test_buy_tolerates_float_rounding_when_spending_everything() -> None:
    portfolio = Portfolio(cash=0.1 + 0.2)  # 0.30000000000000004

    portfolio.buy(one_year_bond(), 0.30000000000000010)

    assert portfolio.cash == 0.0


def test_buy_for_nothing_raises() -> None:
    with pytest.raises(ValueError):
        Portfolio(cash=100.0).buy(one_year_bond(), 0.0)


def test_collect_payments_pays_a_coupon_on_its_date() -> None:
    portfolio = Portfolio(cash=0.0, bonds=[one_year_bond()])

    income = portfolio.collect_payments(T("2024-07-01"), T("2024-07-02"))

    assert income == pytest.approx(2.0)
    assert portfolio.cash == pytest.approx(2.0)
    assert len(portfolio.bonds) == 1


def test_collect_payments_between_coupons_pays_nothing() -> None:
    portfolio = Portfolio(cash=0.0, bonds=[one_year_bond()])

    assert portfolio.collect_payments(T("2024-03-01"), T("2024-03-04")) == 0.0
    assert portfolio.cash == 0.0


def test_collect_payments_at_maturity_repays_face_and_removes_the_bond() -> None:
    portfolio = Portfolio(cash=0.0, bonds=[one_year_bond()])

    income = portfolio.collect_payments(T("2024-12-31"), T("2025-01-02"))

    assert income == pytest.approx(2.0)  # the last coupon is income...
    assert portfolio.cash == pytest.approx(102.0)  # ...the face value is your money back
    assert portfolio.bonds == []


def test_collect_payments_catches_a_coupon_that_fell_on_a_weekend() -> None:
    # 2024-06-02 was a Sunday. A bond with that coupon date pays on the next visit.
    bond = Bond(T("2023-12-02"), T("2024-12-02"), face=100.0, coupon_rate=0.04)
    portfolio = Portfolio(cash=0.0, bonds=[bond])

    income = portfolio.collect_payments(T("2024-05-31"), T("2024-06-03"))  # Fri -> Mon

    assert income == pytest.approx(2.0)
