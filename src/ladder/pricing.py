"""Price bonds as the present value of their cash flows, and convert between price and yield.

Conventions used throughout (see the README's finance assumptions):
- Rates are decimals: 0.05 means 5%. That's what clean_curves returns.
- `ytm` is an annual rate compounded `freq` times a year. With freq=2 this is the
  "bond-equivalent" yield FRED quotes for Treasuries.
- Time is in years, as a float. There are no day-count conventions or settlement lags.
"""

import math

from scipy.optimize import brentq


def cash_flows(
    face: float, coupon_rate: float, years: float, freq: int = 2
) -> list[tuple[float, float]]:
    """List a bond's remaining payments as (years from now, amount), soonest first.

    Payments are counted back from maturity in steps of 1/freq years: the last one is
    at `years`, the one before at `years - 1/freq`, and so on, while the time is still
    after today. Each coupon is face * coupon_rate / freq, and the last payment also
    returns the face value. A zero-coupon bond (coupon_rate 0) pays coupons of 0.

    Examples with face 100, freq 2:
        5-year 5% bond: 2.5 at 0.5, 1.0, ..., 4.5 years, then 102.5 at 5.0 years.
        5% bond with 1.8 years left: payments at 0.3, 0.8, 1.3 and 1.8 years.
        3-month bill (coupon_rate 0, years 0.25): a single 100 at 0.25 years.

    Floating-point noise must not create an extra payment: years = 1.1 - 0.6, which
    Python computes as 0.5000000000000001, still means one payment, not two.

    Args:
        face: Face value, repaid at maturity. Use 100 to get prices "per 100 of face".
        coupon_rate: Annual coupon rate as a decimal (0.05 = 5% a year).
        years: Years until maturity. Must be greater than 0.
        freq: Coupon payments per year (2 for Treasuries).

    Returns:
        A list of (time in years, amount) tuples, sorted by time, soonest first.

    Raises:
        ValueError: if `years` is not greater than 0 (the bond has already matured).
    """
    if years <= 0:
        raise ValueError("Years must be greater than 0")
    # Round the number of periods up (3.6 periods = 4 payments), but take off a hair
    # first so float noise like 1.0000000000000002 periods still counts as 1.
    payments = math.ceil(years * freq - 1e-9)
    flows = []
    for i in range(payments):
        # Count back from maturity in periods, then convert periods to years.
        time = (years * freq - (payments - 1 - i)) / freq
        amt = face * coupon_rate / freq
        if i == payments - 1:
            amt += face
        flows.append((time, amt))
    return flows


def price_bond(face: float, coupon_rate: float, years: float, ytm: float, freq: int = 2) -> float:
    """Price a bond as the present value of its remaining payments at yield `ytm`.

    Each payment is discounted back to today at `ytm`, an annual rate compounded `freq`
    times a year, for however many periods away it is. A payment 0.25 years away is half
    of a half-year period away.

    When `years` isn't a whole number of coupon periods (a 3-month bill, or a bond between
    coupon dates), the result is the full price: it includes the interest that has built
    up since the last coupon, which is what a buyer actually pays.

    Args:
        face: Face value (100 gives a price per 100 of face).
        coupon_rate: Annual coupon rate as a decimal.
        years: Years until maturity. Must be greater than 0.
        ytm: Yield to maturity as a decimal, compounded `freq` times a year.
        freq: Coupon payments per year (2 for Treasuries).

    Returns:
        The price, in the same units as `face`.

    Raises:
        ValueError: if `years` is not greater than 0.
    """
    cash_flows_list = cash_flows(face, coupon_rate, years, freq)
    total = 0.0
    for time, amount in cash_flows_list:
        discount = (1 + ytm / freq) ** (time * freq)
        present_value = amount / discount
        total += present_value
    return total


def yield_to_maturity(
    price: float, face: float, coupon_rate: float, years: float, freq: int = 2
) -> float:
    """Find the yield at which price_bond gives `price`.

    With several payments there's no formula that solves for the yield directly, so this
    searches for it with scipy.optimize.brentq. The search must work for any yield from
    0% (T-bill yields were exactly 0.00% on 104 days since December 2008) up to 20%
    (Treasury yields peaked near 16% in 1982).

    Args:
        price: The bond's price, in the same units as `face`.
        face: Face value.
        coupon_rate: Annual coupon rate as a decimal.
        years: Years until maturity. Must be greater than 0.
        freq: Coupon payments per year.

    Returns:
        The yield to maturity as a decimal, compounded `freq` times a year.

    Raises:
        ValueError: if no yield in the search range gives `price` (for example price <= 0).
    """

    def price_diff(ytm):
        return price_bond(face, coupon_rate, years, ytm, freq) - price

    low, high = 0.0, 0.2
    try:
        ytm = brentq(price_diff, low, high)
        return float(ytm)
    except ValueError as err:
        raise ValueError("No yield in the search range gives the specified price") from err


def durations(
    face: float, coupon_rate: float, years: float, ytm: float, freq: int = 2
) -> tuple[float, float]:
    """Return (Macaulay duration, modified duration), both in years.

    Macaulay duration is the average time until you're paid, where each payment's time
    is weighted by that payment's share of the price (its present value / the price).
    A zero-coupon bond's Macaulay duration equals its maturity.

    Modified duration is Macaulay / (1 + ytm / freq). It measures price risk: if the
    yield rises by 0.01 (one percentage point), the price falls by about
    modified duration percent.

    Args:
        face: Face value.
        coupon_rate: Annual coupon rate as a decimal.
        years: Years until maturity. Must be greater than 0.
        ytm: Yield to maturity as a decimal, compounded `freq` times a year.
        freq: Coupon payments per year.

    Returns:
        (macaulay, modified), both in years.

    Raises:
        ValueError: if `years` is not greater than 0.
    """
    present_values = []
    price = 0.0
    for time, amount in cash_flows(face, coupon_rate, years, freq):
        pv = amount / (1 + ytm / freq) ** (time * freq)
        present_values.append((time, pv))
        price += pv

    macaulay = 0.0
    for time, pv in present_values:
        weight = pv / price
        macaulay += time * weight

    modified = macaulay / (1 + ytm / freq)
    return float(macaulay), float(modified)
