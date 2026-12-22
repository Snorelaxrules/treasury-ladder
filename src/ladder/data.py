"""Download historical Treasury yields from FRED and return them as one table.

FRED (Federal Reserve Economic Data) publishes one daily series per Treasury
maturity, such as DGS3MO (3-month) and DGS10 (10-year). This module gets all of
them and combines them into one "wide" table: one row per date, one column per
maturity in years.

Where the data comes from, checked in this order:
1. data/raw/fredgraph.csv, if it already exists (the cache).
2. The FRED API, using FRED_API_KEY from the environment or the .env file.
   The result is saved as data/raw/fredgraph.csv so later runs skip the download.
3. With no API key, download MANUAL_DOWNLOAD_URL in a browser and save it as
   data/raw/fredgraph.csv. FRED blocks scripts from that URL, so this code never
   tries to download it.

The cache uses the same CSV format as FRED's website download, so a file saved
by hand and a file built from the API are interchangeable. The cache never updates
by itself: if its newest date is more than STALE_AFTER_DAYS old, load_curves warns
you to call load_curves(refresh=True).

Values are returned exactly as FRED publishes them: in percent (4.25 means 4.25%),
with NaN where FRED has no value. Nothing is filled or dropped here; that is
clean.py's job.
"""

import os
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import dotenv_values

# FRED series ID -> maturity in years. The order here sets the column order.
SERIES_MATURITIES: dict[str, float] = {
    "DGS1MO": 1 / 12,
    "DGS3MO": 0.25,
    "DGS6MO": 0.5,
    "DGS1": 1.0,
    "DGS2": 2.0,
    "DGS3": 3.0,
    "DGS5": 5.0,
    "DGS7": 7.0,
    "DGS10": 10.0,
    "DGS20": 20.0,
    "DGS30": 30.0,
}

# This file is src/ladder/data.py, so parents[2] is the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_FILENAME = "fredgraph.csv"  # the name FRED's website gives the download
ENV_FILE = PROJECT_ROOT / ".env"

FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"
MANUAL_DOWNLOAD_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + ",".join(
    SERIES_MATURITIES
)
TIMEOUT_SECONDS = (10, 60)  # (seconds to connect, seconds to wait for data)
STALE_AFTER_DAYS = 14  # longer than any market closure, so only a forgotten refresh trips it


class FredDataError(RuntimeError):
    """Raised when yield data can't be found or downloaded."""


class StaleDataWarning(UserWarning):
    """Warns that the cached data hasn't been refreshed in a while."""


def _today() -> date:
    """Return today's date. A separate function so tests can pretend it's another day."""
    return date.today()


def warn_if_stale(curves: pd.DataFrame, max_age_days: int = STALE_AFTER_DAYS) -> None:
    """Warn if the newest date in `curves` is more than `max_age_days` before today."""
    if curves.empty:
        return
    newest = curves.index.max().date()
    age_days = (_today() - newest).days
    if age_days > max_age_days:
        warnings.warn(
            f"Cached FRED data ends {newest} ({age_days} days ago). "
            "Call load_curves(refresh=True) to download newer data.",
            StaleDataWarning,
            stacklevel=3,  # point at the code that called load_curves, not at this line
        )


def get_api_key() -> str | None:
    """Return the FRED API key, or None if there isn't one.

    A real environment variable wins (handy for CI); otherwise read the .env file.
    """
    key = os.environ.get("FRED_API_KEY") or dotenv_values(ENV_FILE).get("FRED_API_KEY")
    return key or None  # an empty string counts as "no key"


def _fetch_observations(series_id: str, api_key: str) -> dict[str, Any]:
    """Ask the FRED API for every observation of one series; return the parsed JSON.

    The request URL contains the API key, so error messages here never include it.
    """
    params = {"series_id": series_id, "api_key": api_key, "file_type": "json"}
    try:
        response = requests.get(FRED_API_URL, params=params, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as error:
        # requests' own message includes the full URL (and key), so don't chain it.
        raise FredDataError(
            f"Could not reach the FRED API for {series_id} ({type(error).__name__})."
        ) from None

    if response.status_code != 200:
        try:
            detail = str(response.json().get("error_message", ""))
        except ValueError:  # the body wasn't JSON
            detail = ""
        detail = detail.replace(api_key, "***")
        raise FredDataError(
            f"FRED API returned HTTP {response.status_code} for {series_id}. {detail}".strip()
        )
    return response.json()


def parse_api_observations(payload: dict[str, Any], series_id: str) -> pd.Series:
    """Turn one FRED API response into a Series of yields (percent) indexed by date.

    FRED marks a missing value, such as a market holiday, with "."; that becomes NaN.
    """
    observations = payload["observations"]
    dates = pd.to_datetime([obs["date"] for obs in observations])
    values = [float("nan") if obs["value"] == "." else float(obs["value"]) for obs in observations]
    index = pd.DatetimeIndex(dates, name="observation_date")
    return pd.Series(values, index=index, name=series_id, dtype="float64")


def download_from_api(api_key: str) -> pd.DataFrame:
    """Download every series in SERIES_MATURITIES and join them into one table.

    Columns are FRED series IDs, the same layout as a hand-downloaded fredgraph.csv.
    """
    columns = {
        series_id: parse_api_observations(_fetch_observations(series_id, api_key), series_id)
        for series_id in SERIES_MATURITIES
    }
    # A DataFrame built from several Series lines them up by date. A date missing
    # from one series becomes NaN in that column (an "outer join").
    table = pd.DataFrame(columns)
    table.index.name = "observation_date"
    return table.sort_index()


def read_fredgraph_csv(path: Path) -> pd.DataFrame:
    """Read a FRED-format CSV: a date column, then one column per series ID."""
    table = pd.read_csv(path, index_col=0, parse_dates=True, na_values=["."])
    missing = [series_id for series_id in SERIES_MATURITIES if series_id not in table.columns]
    if missing:
        raise FredDataError(
            f"{path} is missing series {', '.join(missing)}. "
            f"Download it again from {MANUAL_DOWNLOAD_URL}"
        )
    return table[list(SERIES_MATURITIES)].astype("float64")


def to_maturity_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Rename series-ID columns (DGS10) to maturities in years (10.0)."""
    curves = table.rename(columns=SERIES_MATURITIES)
    curves.columns = pd.Index(curves.columns, dtype="float64", name="maturity_years")
    curves.index.name = "date"
    return curves


def load_curves(
    raw_dir: Path = RAW_DIR, *, refresh: bool = False, api_key: str | None = None
) -> pd.DataFrame:
    """Return daily Treasury yields: one row per date, one column per maturity.

    Args:
        raw_dir: Folder that holds the cached fredgraph.csv.
        refresh: If True, download fresh data from the API even if a cached file exists.
        api_key: FRED API key. If None, read it from the environment or .env.

    Returns:
        DataFrame indexed by date (oldest first). Columns are maturities in years:
        1/12, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30. Values are in percent, NaN where
        FRED has no value.

    Raises:
        FredDataError: there is no cached file and no API key, or the download failed.

    Warns:
        StaleDataWarning: the cached file's newest date is more than STALE_AFTER_DAYS old.
    """
    path = raw_dir / RAW_FILENAME
    downloaded = refresh or not path.exists()
    if downloaded:
        key = api_key if api_key is not None else get_api_key()
        if not key:
            raise FredDataError(
                f"No yield data at {path} and no FRED API key.\n"
                f"Either set FRED_API_KEY in {ENV_FILE},\n"
                f"or open {MANUAL_DOWNLOAD_URL}\n"
                f"in a browser and save the file as {path}."
            )
        table = download_from_api(key)
        raw_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(path)
    # Always read from the file, so fresh downloads and cached data take the same path.
    curves = to_maturity_columns(read_fredgraph_csv(path))
    if not downloaded:  # right after a download, the data is as new as FRED has
        warn_if_stale(curves)
    return curves
