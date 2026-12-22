"""Read a yield off one day's yield curve at any maturity.

FRED only publishes certain maturities (1 month, 3 months, ..., 30 years). The
backtest needs yields in between: a 4-year ladder rung, or an older bond with
1.8 years left. yield_at fills those in from the published points.
"""

import pandas as pd


def yield_at(curve: pd.Series, maturity: float) -> float:
    """Return the yield at `maturity` years, read off one day's yield curve.

    Args:
        curve: One day's yields, indexed by maturity in years, shortest first,
            e.g. one row of clean_curves' output. It may contain NaN for maturities
            not published that day; those points are ignored.
        maturity: Years to maturity to look up, e.g. 4.0 or 1.8.

    Returns:
        - At a published maturity: that maturity's yield.
        - Between two published maturities: the value on the straight line between
          the two nearest ones (linear interpolation).
        - Shorter than the shortest or longer than the longest published maturity:
          the yield at that end (flat extrapolation).
        Same units as `curve`: percent in, percent out; decimal in, decimal out.
        The input `curve` is not changed.

    Raises:
        ValueError: if `curve` has no non-missing values.
    """

    known = curve.dropna()
    if known.empty:
        raise ValueError("Curve has no yields: every maturity is missing")

    maturities = known.index.to_numpy(dtype=float)
    yields = known.to_numpy(dtype=float)

    if maturity <= maturities[0]:
        return float(yields[0])
    if maturity >= maturities[-1]:
        return float(yields[-1])

    right = 1
    while maturities[right] < maturity:
        right += 1
    left = right - 1

    fraction = (maturity - maturities[left]) / (maturities[right] - maturities[left])

    return float(yields[left] + fraction * yields[right] - yields[left] * fraction)
