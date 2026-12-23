"""Tests for ladder.pricing. Your task: make them all pass.

Each function builds on the one before, so work in this order:
    pytest tests/test_pricing.py -k cash_flows -v
    pytest tests/test_pricing.py -k price_bond -v
    pytest tests/test_pricing.py -k ytm -v
    pytest tests/test_pricing.py -k durations -v
Then all of them:  pytest tests/test_pricing.py -v
"""

import pytest

from ladder.pricing import cash_flows, durations, price_bond, yield_to_maturity

FACE = 100.0


# --- cash_flows ----------------------------------------------------------------------


def test_cash_flows_five_year_bond() -> None:
    flows = cash_flows(FACE, 0.05, 5)

    assert len(flows) == 10  # 5 years x 2 coupons a year
    assert flows[0] == pytest.approx((0.5, 2.5))  # first coupon: 100 * 5% / 2
    assert flows[-1] == pytest.approx((5.0, 102.5))  # last coupon plus the face value


def test_cash_flows_count_back_from_maturity() -> None:
    # 1.8 years left: the last payment is at 1.8, then every half-year before it.
    times = [t for t, _ in cash_flows(FACE, 0.05, 1.8)]

    assert times == pytest.approx([0.3, 0.8, 1.3, 1.8])


def test_cash_flows_three_month_bill_has_one_payment() -> None:
    flows = cash_flows(FACE, 0.0, 0.25)

    assert len(flows) == 1
    assert flows[0] == pytest.approx((0.25, 100.0))


def test_cash_flows_ignore_float_noise() -> None:
    years = 1.1 - 0.6  # should be 0.5, but Python gives 0.5000000000000001

    flows = cash_flows(FACE, 0.05, years)

    assert len(flows) == 1  # not a second payment a hair after today
    assert flows[0] == pytest.approx((0.5, 102.5))


@pytest.mark.parametrize("years", [0.0, -1.0])
def test_cash_flows_reject_matured_bonds(years: float) -> None:
    with pytest.raises(ValueError):
        cash_flows(FACE, 0.05, years)


# --- price_bond ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("coupon_rate", "years", "ytm", "expected"),
    [
        (0.05, 5, 0.05, 100.0),  # coupon rate = yield
        (0.05, 5, 0.06, 95.7349),  # coupon rate < yield
        (0.05, 5, 0.04, 104.4913),  # coupon rate > yield
        (0.0, 1, 0.04, 96.1169),  # 1-year zero-coupon bond
    ],
)
def test_price_bond_task_checks(
    coupon_rate: float, years: float, ytm: float, expected: float
) -> None:
    assert price_bond(FACE, coupon_rate, years, ytm) == pytest.approx(expected, abs=1e-4)


def test_price_bond_hand_example() -> None:
    # The lesson's 3-year bond: 4% coupon paid once a year, 5% yield.
    assert price_bond(FACE, 0.04, 3, 0.05, freq=1) == pytest.approx(97.2768, abs=1e-4)


def test_price_bond_at_zero_yield_is_the_sum_of_payments() -> None:
    # Real data has 0.00% T-bill yields. At 0%, nothing is discounted: 4 x 2.5 + 100.
    assert price_bond(FACE, 0.05, 2, 0.0) == pytest.approx(110.0)


def test_price_bond_three_month_bill() -> None:
    # One payment, half of a half-year period away.
    assert price_bond(FACE, 0.0, 0.25, 0.04) == pytest.approx(99.0148, abs=1e-4)


def test_price_bond_between_coupon_dates_includes_built_up_interest() -> None:
    # A 5% bond at a 5% yield is worth 100 on a coupon date. 0.2 years later (1.8 years
    # left), 0.4 of a period's interest has built up, growing at 2.5% per period.
    assert price_bond(FACE, 0.05, 1.8, 0.05) == pytest.approx(100 * 1.025**0.4)


def test_price_bond_returns_a_float() -> None:
    assert isinstance(price_bond(FACE, 0.05, 5, 0.06), float)


def test_price_bond_rejects_a_matured_bond() -> None:
    with pytest.raises(ValueError):
        price_bond(FACE, 0.05, 0.0, 0.05)


# --- yield_to_maturity ---------------------------------------------------------------


def test_ytm_task_check() -> None:
    assert yield_to_maturity(95.7349, FACE, 0.05, 5) == pytest.approx(0.06, abs=1e-6)


def test_ytm_of_a_par_bond_is_its_coupon_rate() -> None:
    assert yield_to_maturity(100.0, FACE, 0.05, 5) == pytest.approx(0.05, abs=1e-9)


def test_ytm_zero_coupon() -> None:
    assert yield_to_maturity(96.1169, FACE, 0.0, 1) == pytest.approx(0.04, abs=1e-6)


@pytest.mark.parametrize("ytm", [0.0, 0.03, 0.16, 0.20])
def test_ytm_round_trip(ytm: float) -> None:
    # Price a bond at a known yield, then recover that yield from the price.
    # 0% and 16% both happened in the data.
    price = price_bond(FACE, 0.05, 5, ytm)

    assert yield_to_maturity(price, FACE, 0.05, 5) == pytest.approx(ytm, abs=1e-9)


@pytest.mark.parametrize("price", [0.0, -5.0])
def test_ytm_impossible_price_raises(price: float) -> None:
    with pytest.raises(ValueError):
        yield_to_maturity(price, FACE, 0.05, 5)


# --- durations -----------------------------------------------------------------------


def test_durations_task_check() -> None:
    macaulay, modified = durations(FACE, 0.05, 5, 0.05)

    assert macaulay == pytest.approx(4.4854, abs=1e-4)  # "about 4.49 years"
    assert modified == pytest.approx(4.3760, abs=1e-4)  # "about 4.38 years"


def test_durations_hand_example() -> None:
    macaulay, modified = durations(FACE, 0.04, 3, 0.05, freq=1)

    assert macaulay == pytest.approx(2.8844, abs=1e-4)
    assert modified == pytest.approx(2.7470, abs=1e-4)


@pytest.mark.parametrize("years", [3.0, 0.25])
def test_durations_zero_coupon_equals_maturity(years: float) -> None:
    macaulay, _ = durations(FACE, 0.0, years, 0.04)

    assert macaulay == pytest.approx(years)


def test_durations_higher_coupon_means_shorter() -> None:
    # More of your money comes back early, so the average wait is shorter.
    assert durations(FACE, 0.08, 5, 0.05)[0] < durations(FACE, 0.02, 5, 0.05)[0]


def test_durations_modified_predicts_the_price_change() -> None:
    # Nudge the yield 0.01 percentage points down and up, and measure how fast the price
    # moves. Modified duration says the price falls modified * price per 1.00 of yield.
    ytm, bump = 0.05, 0.0001
    price = price_bond(FACE, 0.05, 5, ytm)
    up = price_bond(FACE, 0.05, 5, ytm + bump)
    down = price_bond(FACE, 0.05, 5, ytm - bump)
    measured = -(up - down) / (2 * bump) / price

    _, modified = durations(FACE, 0.05, 5, ytm)

    assert modified == pytest.approx(measured, rel=1e-6)
