"""Run a strategy through history one date at a time and record what the portfolio is worth.

On each date, in this order:
1. Cash earns interest since the previous date, at the previous date's 3-month yield.
2. Bonds pay the coupons that came due; matured bonds repay their face value.
3. The strategy looks at today's curve and the portfolio, and returns buy orders.
4. Orders are filled at today's prices: each buys a newly issued bond at par.
5. Every bond is marked to market, and the day's totals are recorded.

Only information available on a date is used on that date: today's curve prices today's
trades, and cash earns the rate that was known when the period started.
"""

import math
from dataclasses import dataclass
from typing import Protocol

import pandas as pd

from ladder.curve import yield_at
from ladder.portfolio import COUPONS_PER_YEAR, Bond, Portfolio, year_fraction
from ladder.pricing import price_bond

CASH_MATURITY = 0.25  # uninvested cash earns the 3-month Treasury yield
RECORD_COLUMNS = ["total_value", "bond_value", "cash", "coupon_income"]


@dataclass(frozen=True)
class Order:
    """Buy a newly issued Treasury: spend `cash` on one maturing `term_years` from today.

    `term_years` must be a whole number of months: 0.25 is a 3-month bill, 5 a 5-year note.
    """

    term_years: float
    cash: float


class Strategy(Protocol):
    """Anything with an on_date method like this one can be run by the engine."""

    def on_date(
        self, date: pd.Timestamp, curve_row: pd.Series, portfolio: Portfolio
    ) -> list[Order]:
        """Return today's buy orders. Read `portfolio` but don't change it."""
        ...


def grow_cash(cash: float, annual_yield: float, years: float) -> float:
    """Grow `cash` for `years` at `annual_yield`, compounded twice a year like bond yields."""
    return cash * (1 + annual_yield / COUPONS_PER_YEAR) ** (COUPONS_PER_YEAR * years)


def issue_bond(order: Order, date: pd.Timestamp, curve_row: pd.Series) -> Bond:
    """Create the bond that `order` buys on `date`, issued at today's yields.

    Terms under 1 year are T-bills: no coupon, bought below face value. Terms of 1 year
    or more pay a coupon equal to today's yield for that term. FRED's yields are par
    yields, so such a bond costs exactly its face value.

    Raises:
        ValueError: if `order.term_years` is not a whole number of months (at least 1).
    """
    months = round(order.term_years * 12)
    if months < 1 or not math.isclose(months, order.term_years * 12, abs_tol=1e-9):
        raise ValueError(f"term_years must be a whole number of months, got {order.term_years}")

    maturity = date + pd.DateOffset(months=months)
    years = year_fraction(date, maturity)  # usually exactly term_years
    ytm = yield_at(curve_row, years)
    coupon_rate = 0.0 if months < 12 else ytm
    price_per_unit_of_face = price_bond(1.0, coupon_rate, years, ytm, COUPONS_PER_YEAR)
    face = order.cash / price_per_unit_of_face
    return Bond(purchase_date=date, maturity_date=maturity, face=face, coupon_rate=coupon_rate)


def run_backtest(
    curves: pd.DataFrame, strategy: Strategy, initial_cash: float = 100.0
) -> pd.DataFrame:
    """Run `strategy` over every date in `curves` and return the portfolio's daily record.

    Args:
        curves: Yield curves from clean_curves: one row per date (oldest first), one
            column per maturity in years, yields as decimals.
        strategy: Decides what to buy each date (see Strategy).
        initial_cash: Cash on the first date. 100 makes the values read as an index.

    Returns:
        A DataFrame indexed by date with columns:
            total_value: cash plus the market value of all bonds, after the day's trades.
            bond_value: market value of the bonds alone.
            cash: uninvested cash.
            coupon_income: coupons received that day (face value repaid is not income).

    Raises:
        ValueError: if `curves` is empty or its dates are not in increasing order, or if
            the strategy orders more than the available cash or an invalid term.
    """
    if curves.empty:
        raise ValueError("curves has no dates")
    if not curves.index.is_monotonic_increasing:
        raise ValueError("curves must be sorted by date, oldest first")

    portfolio = Portfolio(cash=initial_cash)
    records = []
    previous_date: pd.Timestamp | None = None
    previous_cash_yield = 0.0

    for label, curve_row in curves.iterrows():
        date = pd.Timestamp(label)
        coupon_income = 0.0

        if previous_date is not None:
            # 1. Interest on cash, at the rate known at the start of the period.
            step = year_fraction(previous_date, date)
            portfolio.cash = grow_cash(portfolio.cash, previous_cash_yield, step)
            # 2. Coupons and matured bonds since the previous date.
            coupon_income = portfolio.collect_payments(previous_date, date)

        # 3 and 4. The strategy decides; buys are filled at today's yields.
        for order in strategy.on_date(date, curve_row, portfolio):
            portfolio.buy(issue_bond(order, date, curve_row), order.cash)

        # 5. Mark to market and record the end-of-day state.
        bond_value = portfolio.bonds_value(date, curve_row)
        records.append(
            {
                "date": date,
                "total_value": portfolio.cash + bond_value,
                "bond_value": bond_value,
                "cash": portfolio.cash,
                "coupon_income": coupon_income,
            }
        )

        previous_date = date
        previous_cash_yield = yield_at(curve_row, CASH_MATURITY)

    return pd.DataFrame.from_records(records, index="date", columns=["date", *RECORD_COLUMNS])
