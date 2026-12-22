"""Tests for ladder.clean.clean_curves. Your task: make them all pass.

Run just these with:  pytest tests/test_clean.py -v

Each test builds a tiny raw table by hand (percent, NaN for missing), the same
shape data.load_curves returns, using 5 maturities to keep things short.
"""

import numpy as np
import pandas as pd
import pytest

from ladder import data
from ladder.clean import clean_curves

NAN = np.nan
MATURITIES = [0.25, 1.0, 2.0, 5.0, 10.0]


def make_curves(rows: dict[str, list[float]]) -> pd.DataFrame:
    """Build a small raw yield table: {date: [yield for each of MATURITIES]}."""
    index = pd.DatetimeIndex(list(rows), name="date")
    columns = pd.Index(MATURITIES, name="maturity_years")
    return pd.DataFrame(list(rows.values()), index=index, columns=columns)


def make_gap_table() -> pd.DataFrame:
    """8 trading days where the 1-year yield is known on day 0, then missing for 7 days."""
    dates = pd.bdate_range("2024-03-01", periods=8, name="date")
    table = pd.DataFrame(
        {
            0.25: [5.40] * 8,
            1.0: [5.00] + [NAN] * 7,
            2.0: [4.60] * 8,
            5.0: [4.20] * 8,
            10.0: [4.20] * 8,
        },
        index=dates,
    )
    table.columns.name = "maturity_years"
    return table


def day(text: str) -> pd.Timestamp:
    return pd.Timestamp(text)


# --- Required behavior ------------------------------------------------------------


def test_drops_holiday_row_of_all_nans() -> None:
    raw = make_curves(
        {
            "2024-12-24": [4.40, 4.24, 4.29, 4.43, 4.59],
            "2024-12-25": [NAN, NAN, NAN, NAN, NAN],  # Christmas: market closed
            "2024-12-26": [4.35, 4.23, 4.30, 4.42, 4.58],
        }
    )

    cleaned = clean_curves(raw)

    assert list(cleaned.index) == [day("2024-12-24"), day("2024-12-26")]


def test_short_gap_in_one_maturity_is_forward_filled() -> None:
    raw = make_curves(
        {
            "2024-03-04": [5.40, 5.00, 4.60, 4.20, 4.20],
            "2024-03-05": [5.41, NAN, 4.61, 4.21, 4.21],  # 1-year missing for 2 days
            "2024-03-06": [5.42, NAN, 4.62, 4.22, 4.22],
            "2024-03-07": [5.43, 5.03, 4.63, 4.23, 4.23],
        }
    )

    cleaned = clean_curves(raw)

    assert len(cleaned) == 4
    assert cleaned.loc[day("2024-03-05"), 1.0] == pytest.approx(0.0500)  # carried forward
    assert cleaned.loc[day("2024-03-06"), 1.0] == pytest.approx(0.0500)
    assert cleaned.loc[day("2024-03-07"), 1.0] == pytest.approx(0.0503)  # real value again


def test_fill_stops_after_5_days() -> None:
    cleaned = clean_curves(make_gap_table())

    one_year = cleaned[1.0]
    assert one_year.iloc[1:6].tolist() == pytest.approx([0.05] * 5)  # gap days 1-5 filled
    assert one_year.iloc[6:].isna().all()  # gap days 6-7 stay missing
    assert len(cleaned) == 8  # every row still has 4 of 5 maturities, so none dropped


def test_fill_limit_uses_the_max_fill_days_argument() -> None:
    cleaned = clean_curves(make_gap_table(), max_fill_days=2)

    one_year = cleaned[1.0]
    assert one_year.iloc[1:3].tolist() == pytest.approx([0.05] * 2)
    assert one_year.iloc[3:].isna().all()


def test_row_with_fewer_than_4_maturities_is_dropped() -> None:
    raw = make_curves(
        {
            "1982-01-04": [NAN, NAN, 13.87, 14.15, 14.19],  # 3 values, nothing earlier to copy
            "1982-01-05": [12.20, 13.83, 14.09, 14.41, 14.44],
        }
    )

    cleaned = clean_curves(raw)

    assert list(cleaned.index) == [day("1982-01-05")]


# --- Details the docstring promises -----------------------------------------------


def test_row_completed_by_forward_fill_is_kept() -> None:
    raw = make_curves(
        {
            "1982-01-04": [11.87, 13.56, 13.87, 14.15, 14.19],
            "1982-01-05": [NAN, NAN, 14.09, 14.41, 14.44],  # 3 values, but 2 can be filled
        }
    )

    cleaned = clean_curves(raw)

    assert len(cleaned) == 2
    assert cleaned.loc[day("1982-01-05"), 0.25] == pytest.approx(0.1187)


def test_does_not_fill_before_a_maturity_starts() -> None:
    # Like the 1-month series, which only begins in 2001: earlier rows have no value.
    raw = make_curves(
        {
            "2001-07-27": [NAN, 3.50, 3.80, 4.50, 5.10],
            "2001-07-30": [NAN, 3.51, 3.81, 4.51, 5.11],
            "2001-07-31": [3.60, 3.52, 3.82, 4.52, 5.12],
        }
    )

    cleaned = clean_curves(raw)

    assert cleaned[0.25].isna().sum() == 2


def test_converts_percent_to_decimal_and_keeps_columns() -> None:
    raw = make_curves({"2024-12-24": [4.40, 4.24, 4.29, 4.43, 4.59]})

    cleaned = clean_curves(raw)

    assert list(cleaned.columns) == MATURITIES
    assert cleaned.loc[day("2024-12-24")].tolist() == pytest.approx(
        [0.0440, 0.0424, 0.0429, 0.0443, 0.0459]
    )


def test_does_not_modify_the_input() -> None:
    raw = make_curves(
        {
            "2024-12-24": [4.40, 4.24, 4.29, 4.43, 4.59],
            "2024-12-25": [NAN, NAN, NAN, NAN, NAN],
            "2024-12-26": [4.35, NAN, 4.30, 4.42, 4.58],
        }
    )
    before = raw.copy()

    clean_curves(raw)

    pd.testing.assert_frame_equal(raw, before)


# --- Real data (skipped if you haven't downloaded it) -----------------------------


@pytest.mark.skipif(
    not (data.RAW_DIR / data.RAW_FILENAME).exists(), reason="no data/raw/fredgraph.csv yet"
)
def test_real_data_comes_out_clean() -> None:
    raw = data.load_curves()

    cleaned = clean_curves(raw)

    holidays = raw.isna().all(axis=1)
    assert len(cleaned) == (~holidays).sum()  # on today's data, only holidays get dropped
    assert (cleaned.notna().sum(axis=1) >= 4).all()
    assert cleaned.max().max() < 0.25  # decimals: the 1981 peak was about 17%, i.e. 0.17
