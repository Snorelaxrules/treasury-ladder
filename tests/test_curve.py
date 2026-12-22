"""Tests for ladder.curve.yield_at. Your task: make them all pass.

Run just these with:  pytest tests/test_curve.py -v
"""

import numpy as np
import pandas as pd
import pytest

from ladder import data
from ladder.clean import clean_curves
from ladder.curve import yield_at

NAN = np.nan


def make_curve(points: dict[float, float]) -> pd.Series:
    """One day's yields, indexed by maturity in years."""
    return pd.Series(points, dtype="float64")


def simple_curve() -> pd.Series:
    """The curve from the task: 1y = 4.0, 2y = 4.5, 5y = 5.0 (percent)."""
    return make_curve({1.0: 4.0, 2.0: 4.5, 5.0: 5.0})


# --- The examples from the task ---------------------------------------------------


@pytest.mark.parametrize(
    ("maturity", "expected"),
    [
        (1.5, 4.25),  # halfway between 1y (4.0) and 2y (4.5)
        (3.5, 4.75),  # halfway between 2y (4.5) and 5y (5.0)
        (0.5, 4.0),  # shorter than the shortest: flat at the 1y yield
        (7.0, 5.0),  # longer than the longest: flat at the 5y yield
        (2.0, 4.5),  # exactly on a published maturity
    ],
)
def test_examples_from_the_task(maturity: float, expected: float) -> None:
    assert yield_at(simple_curve(), maturity) == pytest.approx(expected)


# --- More interpolation -----------------------------------------------------------


def test_both_ends_return_their_own_yields() -> None:
    assert yield_at(simple_curve(), 1.0) == pytest.approx(4.0)
    assert yield_at(simple_curve(), 5.0) == pytest.approx(5.0)


def test_uneven_spacing_is_not_just_the_average() -> None:
    # 4 years is two-thirds of the way from 2y to 5y, not halfway.
    assert yield_at(simple_curve(), 4.0) == pytest.approx(4.833333)


def test_older_bond_uses_its_remaining_maturity() -> None:
    # A 5-year bond bought 3.2 years ago has 1.8 years left.
    remaining = 5.0 - 3.2  # really 1.7999999999999998: floats aren't exact, hence approx
    assert yield_at(simple_curve(), remaining) == pytest.approx(4.4)


def test_returns_a_float() -> None:
    assert isinstance(yield_at(simple_curve(), 3.5), float)


# --- Missing maturities (real rows from clean_curves have these) ------------------


def test_skips_a_missing_maturity_in_the_middle() -> None:
    curve = make_curve({1.0: 4.0, 2.0: NAN, 5.0: 5.0})  # 2y not published that day

    assert yield_at(curve, 2.0) == pytest.approx(4.25)  # straight line from 1y to 5y
    assert yield_at(curve, 3.0) == pytest.approx(4.5)


def test_skips_a_missing_maturity_at_the_short_end() -> None:
    curve = make_curve({0.25: NAN, 1.0: 4.0, 2.0: 4.5})  # like the 1-month before 2001

    assert yield_at(curve, 0.1) == pytest.approx(4.0)  # flat from the shortest *published*


def test_single_point_curve_is_flat_everywhere() -> None:
    curve = make_curve({2.0: 4.5})

    assert yield_at(curve, 0.5) == pytest.approx(4.5)
    assert yield_at(curve, 10.0) == pytest.approx(4.5)


def test_all_missing_raises_value_error() -> None:
    with pytest.raises(ValueError):
        yield_at(make_curve({1.0: NAN, 2.0: NAN}), 1.5)


def test_does_not_modify_the_curve() -> None:
    curve = make_curve({1.0: 4.0, 2.0: NAN, 5.0: 5.0})
    before = curve.copy()

    yield_at(curve, 3.0)

    pd.testing.assert_series_equal(curve, before)


# --- Real data (skipped if you haven't downloaded it) -----------------------------


@pytest.mark.skipif(
    not (data.RAW_DIR / data.RAW_FILENAME).exists(), reason="no data/raw/fredgraph.csv yet"
)
def test_real_four_year_yield() -> None:
    curves = clean_curves(data.load_curves())
    christmas_eve = curves.loc[pd.Timestamp("2024-12-24")]  # 3y = 4.36%, 5y = 4.43%

    # There's no 4-year Treasury; it's halfway between 3y and 5y, in decimals.
    assert yield_at(christmas_eve, 4.0) == pytest.approx(0.04395)
