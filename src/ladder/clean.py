"""Clean raw FRED yields so every row is a usable yield curve.

Input: the wide table from data.load_curves (percent, NaN where FRED has no value).
Output: the same layout with holidays removed, short gaps filled, rows with too
little data dropped, and yields converted from percent to decimals.
"""

import pandas as pd


def clean_curves(df: pd.DataFrame, max_fill_days: int = 5, min_maturities: int = 4) -> pd.DataFrame:
    """Return a cleaned copy of a raw yield table.

    Args:
        df: Raw yields from data.load_curves. Rows are dates (oldest first), columns
            are maturities in years, values are percent with NaN where missing.
        max_fill_days: The most consecutive missing values in one maturity that get
            filled by carrying the last known value forward. Counts rows (trading
            days), not calendar days.
        min_maturities: After filling, a row needs at least this many maturities
            with values to be kept.

    Returns:
        A new DataFrame with the same columns, where:
        - rows where every maturity is missing (market holidays) are gone;
        - in each maturity, up to `max_fill_days` missing values in a row are filled
          with the last value before the gap; anything past that limit stays NaN;
        - nothing is filled before a maturity's first value;
        - rows with fewer than `min_maturities` values, after filling, are gone;
        - yields are decimals, not percent (4.25 becomes 0.0425).
        The input `df` is not changed.
    """
    # TODO 1: Remove holiday rows (rows where every maturity is missing).
    df_cleaned = df.dropna(how="all")

    # TODO 2: In each maturity, fill short gaps from the last known value,
    #         at most `max_fill_days` in a row.
    df_filled = df_cleaned.ffill(limit=max_fill_days)
    # TODO 3: Remove rows that still have fewer than `min_maturities` values.
    df_filtered = df_filled.dropna(thresh=min_maturities)

    # TODO 4: Convert percent to decimal.
    df_final = df_filtered / 100

    # TODO 5: Return the result. Make sure `df` itself is never modified.
    return df_final
