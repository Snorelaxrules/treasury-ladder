"""What the backtest owns: Treasury bonds and cash.

A Bond is one holding whose terms are fixed at purchase. A Portfolio is cash plus a list
of bonds, and knows how to collect the payments those bonds make. Prices come from
pricing.py and yields from curve.py; this file adds calendar dates on top of them.

Time is measured with the 30/360 day count: every month counts as 30 days and every year
as 360. That makes "6 months later" exactly 0.5 years, so a bond's real coupon dates line
up with the half-year steps that pricing.cash_flows counts back from maturity.
"""

from dataclasses import dataclass, field

import pandas as pd

from ladder.curve import yield_at
from ladder.pricing import cash_flows, price_bond

COUPONS_PER_YEAR = 2  # Treasury notes and bonds pay interest twice a year

# An order that spends "all the cash" can overshoot it by float rounding (1e-14 or so).
CASH_TOLERANCE = 1e-9


def year_fraction(start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Years from `start` to `end` under the 30/360 day count; negative if `end` is earlier.

    Every month counts as 30 days and every year as 360, so 2024-01-02 to 2024-07-02 is
    exactly 0.5. Day 31 counts as day 30, and so does an end on the 31st when the start
    is on the 30th or 31st (the "bond basis" rules).
    """
    start_day = min(start.day, 30)
    end_day = min(end.day, 30) if start_day == 30 else end.day
    days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (end_day - start_day)
    return days / 360


@dataclass(frozen=True)
class Bond:
    """One Treasury holding. Frozen: a bond's terms never change after it is bought."""

    purchase_date: pd.Timestamp
    maturity_date: pd.Timestamp
    face: float
    coupon_rate: float  # annual, as a decimal; 0.0 for a T-bill

    @property
    def coupon(self) -> float:
        """The amount of each coupon payment (0.0 for a T-bill)."""
        return self.face * self.coupon_rate / COUPONS_PER_YEAR

    def years_left(self, on: pd.Timestamp) -> float:
        """Years from `on` until maturity (0 or negative once the bond has matured)."""
        return year_fraction(on, self.maturity_date)

    def payments_left(self, on: pd.Timestamp) -> int:
        """How many payments the bond still owes after the end of `on`; 0 once matured.

        Uses the same cash_flows that pricing uses, so a payment stops counting toward
        the bond's price on exactly the day the engine moves it into cash.
        """
        years = self.years_left(on)
        if years <= 0:
            return 0
        return len(cash_flows(self.face, self.coupon_rate, years, COUPONS_PER_YEAR))

    def market_value(self, on: pd.Timestamp, curve_row: pd.Series) -> float:
        """Full price on `on`, at the curve's yield for the bond's remaining maturity.

        A 5-year bond bought 3.2 years ago is priced off the 1.8-year yield.
        """
        years = self.years_left(on)
        ytm = yield_at(curve_row, years)
        return price_bond(self.face, self.coupon_rate, years, ytm, COUPONS_PER_YEAR)


@dataclass
class Portfolio:
    """Cash plus the bonds currently held. Strategies read it; only the engine changes it."""

    cash: float
    bonds: list[Bond] = field(default_factory=list)

    def buy(self, bond: Bond, cost: float) -> None:
        """Pay `cost` out of cash and start holding `bond`.

        Raises:
            ValueError: if `cost` is not positive or is more than the cash available.
        """
        if cost <= 0:
            raise ValueError(f"A purchase must cost more than 0, got {cost}")
        if cost > self.cash + CASH_TOLERANCE:
            raise ValueError(f"Order costs {cost:.4f} but only {self.cash:.4f} cash is available")
        self.cash = max(self.cash - cost, 0.0)  # max() absorbs float rounding below zero
        self.bonds.append(bond)

    def collect_payments(self, since: pd.Timestamp, on: pd.Timestamp) -> float:
        """Move every payment made after `since`, up to and including `on`, into cash.

        A payment counts as made when it drops out of the bond's remaining payments.
        A coupon falling on a weekend or holiday therefore arrives on the next date the
        engine visits, without extra interest, which is also how the Treasury pays.
        Matured bonds repay their face value and leave the portfolio.

        Returns:
            The coupon income received. Repaid face value goes into cash too, but it is
            the investor's own money coming back, not income.
        """
        coupon_income = 0.0
        still_held = []
        for bond in self.bonds:
            remaining = bond.payments_left(on)
            coupon_income += (bond.payments_left(since) - remaining) * bond.coupon
            if remaining == 0:
                self.cash += bond.face
            else:
                still_held.append(bond)
        self.cash += coupon_income
        self.bonds = still_held
        return coupon_income

    def bonds_value(self, on: pd.Timestamp, curve_row: pd.Series) -> float:
        """Market value of all bonds held, using `curve_row` (one day's yields)."""
        return sum((bond.market_value(on, curve_row) for bond in self.bonds), 0.0)
