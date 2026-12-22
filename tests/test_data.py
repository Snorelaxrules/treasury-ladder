"""Tests for ladder.data.

They use two small samples of real FRED data saved in tests/fixtures/, so no test
touches the network:
- fredgraph_sample.csv: 11 rows in the format FRED's website downloads.
- fred_api_DGS10_sample.json: a real FRED API response for DGS10, 2024-12-23 to 12-27.
"""

import json
import math
import shutil
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import requests

from ladder import data

FIXTURES = Path(__file__).parent / "fixtures"
CSV_SAMPLE = FIXTURES / "fredgraph_sample.csv"
API_SAMPLE = FIXTURES / "fred_api_DGS10_sample.json"

EXPECTED_SERIES = [
    "DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3",
    "DGS5", "DGS7", "DGS10", "DGS20", "DGS30",
]  # fmt: skip
EXPECTED_MATURITIES = [1 / 12, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0]
FAKE_KEY = "abcdefghijklmnopqrstuvwxyz123456"


def pretend_today(monkeypatch: pytest.MonkeyPatch, today: date) -> None:
    monkeypatch.setattr(data, "_today", lambda: today)


@pytest.fixture(autouse=True)
def sample_is_fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend it's 3 days after the samples end (2024-12-27), so no test warns by accident.

    autouse=True means every test in this file gets this without asking for it.
    Tests about the stale-data warning pick their own date with pretend_today().
    """
    pretend_today(monkeypatch, date(2024, 12, 30))


def day(text: str) -> pd.Timestamp:
    return pd.Timestamp(text)


def load_api_sample() -> dict[str, Any]:
    return json.loads(API_SAMPLE.read_text())


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if the code tries to call the FRED API."""

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("this test should not use the network")

    monkeypatch.setattr(data, "_fetch_observations", fail)


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Answer every FRED API request with the saved sample.

    Returns the list of series IDs requested, so tests can count downloads.
    """
    requested: list[str] = []

    def fake_fetch(series_id: str, api_key: str) -> dict[str, Any]:
        requested.append(series_id)
        return load_api_sample()

    monkeypatch.setattr(data, "_fetch_observations", fake_fetch)
    return requested


class FakeResponse:
    """Just enough of requests.Response for _fetch_observations."""

    def __init__(self, status_code: int, body: dict[str, Any]) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> dict[str, Any]:
        return self._body


# --- Column layout --------------------------------------------------------------


def test_series_ids_map_to_maturities_in_years() -> None:
    assert list(data.SERIES_MATURITIES) == EXPECTED_SERIES
    assert list(data.SERIES_MATURITIES.values()) == pytest.approx(EXPECTED_MATURITIES)


# --- Reading the cache ------------------------------------------------------------


def test_load_curves_reads_cached_file_without_network(tmp_path: Path, no_network: None) -> None:
    shutil.copy(CSV_SAMPLE, tmp_path / data.RAW_FILENAME)

    curves = data.load_curves(tmp_path)

    assert list(curves.columns) == pytest.approx(EXPECTED_MATURITIES)
    assert curves.index.name == "date"
    assert curves.index.is_monotonic_increasing
    assert len(curves) == 11
    assert (curves.dtypes == "float64").all()
    # Values stay in percent, exactly as FRED published them.
    assert curves.loc[day("2024-12-24"), 10.0] == 4.59
    assert curves.loc[day("2024-12-24"), 0.25] == 4.40


def test_missing_values_are_nan(tmp_path: Path, no_network: None) -> None:
    shutil.copy(CSV_SAMPLE, tmp_path / data.RAW_FILENAME)

    curves = data.load_curves(tmp_path)

    # Christmas: the market is closed, so every maturity is blank.
    assert curves.loc[day("2024-12-25")].isna().all()
    # 1982: the 1-month series doesn't start until 2001, but 3-month exists.
    assert math.isnan(curves.loc[day("1982-01-04"), 1 / 12])
    assert curves.loc[day("1982-01-04"), 0.25] == 11.87


def test_csv_missing_a_series_raises(tmp_path: Path) -> None:
    partial = tmp_path / data.RAW_FILENAME
    partial.write_text("observation_date,DGS10\n2024-12-24,4.59\n")

    with pytest.raises(data.FredDataError, match="missing series"):
        data.read_fredgraph_csv(partial)


# --- Parsing the API --------------------------------------------------------------


def test_parse_api_observations_turns_dot_into_nan() -> None:
    series = data.parse_api_observations(load_api_sample(), "DGS10")

    assert series.name == "DGS10"
    assert list(series.index) == [
        day("2024-12-23"),
        day("2024-12-24"),
        day("2024-12-25"),
        day("2024-12-26"),
        day("2024-12-27"),
    ]
    assert series[day("2024-12-23")] == 4.59
    assert math.isnan(series[day("2024-12-25")])  # FRED sent "."


def test_api_and_csv_give_the_same_numbers() -> None:
    from_api = data.parse_api_observations(load_api_sample(), "DGS10")
    from_csv = data.read_fredgraph_csv(CSV_SAMPLE)["DGS10"]

    pd.testing.assert_series_equal(from_api, from_csv.loc[from_api.index])


# --- Downloading and caching ------------------------------------------------------


def test_downloads_with_key_then_reuses_cache(tmp_path: Path, fake_api: list[str]) -> None:
    curves = data.load_curves(tmp_path, api_key=FAKE_KEY)

    assert (tmp_path / data.RAW_FILENAME).exists()
    assert fake_api == EXPECTED_SERIES  # one request per series
    assert curves.loc[day("2024-12-26"), 10.0] == 4.58

    data.load_curves(tmp_path, api_key=FAKE_KEY)
    assert len(fake_api) == 11  # the second call read the file; no new requests


def test_refresh_downloads_again(tmp_path: Path, fake_api: list[str]) -> None:
    data.load_curves(tmp_path, api_key=FAKE_KEY)
    data.load_curves(tmp_path, api_key=FAKE_KEY, refresh=True)

    assert len(fake_api) == 22


def test_cached_file_uses_fred_website_format(tmp_path: Path, fake_api: list[str]) -> None:
    data.load_curves(tmp_path, api_key=FAKE_KEY)

    header = (tmp_path / data.RAW_FILENAME).read_text().splitlines()[0]
    assert header == "observation_date," + ",".join(EXPECTED_SERIES)


def test_no_file_and_no_key_raises_helpful_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_network: None
) -> None:
    monkeypatch.setattr(data, "get_api_key", lambda: None)

    with pytest.raises(data.FredDataError, match="FRED_API_KEY"):
        data.load_curves(tmp_path)


# --- Stale-data warning -----------------------------------------------------------


def test_warns_when_cached_data_is_old(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_network: None
) -> None:
    shutil.copy(CSV_SAMPLE, tmp_path / data.RAW_FILENAME)
    pretend_today(monkeypatch, date(2025, 2, 1))

    with pytest.warns(data.StaleDataWarning, match=r"ends 2024-12-27 \(36 days ago\)") as record:
        data.load_curves(tmp_path)

    assert "refresh=True" in str(record[0].message)
    assert record[0].filename == __file__  # the warning points at the caller's line


@pytest.mark.parametrize(
    ("today", "should_warn"),
    [
        (date(2025, 1, 10), False),  # 14 days old: right at the limit, still fine
        (date(2025, 1, 11), True),  # 15 days old: one day past the limit
    ],
)
def test_stale_limit_is_more_than_14_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, today: date, should_warn: bool
) -> None:
    shutil.copy(CSV_SAMPLE, tmp_path / data.RAW_FILENAME)
    pretend_today(monkeypatch, today)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        data.load_curves(tmp_path)

    warned = any(issubclass(w.category, data.StaleDataWarning) for w in record)
    assert warned == should_warn


def test_no_warning_right_after_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_api: list[str]
) -> None:
    # Even years later, freshly downloaded data is as new as FRED has, so don't nag.
    pretend_today(monkeypatch, date(2030, 1, 1))

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # turn any warning into a test failure
        data.load_curves(tmp_path, api_key=FAKE_KEY)


# --- The API key ------------------------------------------------------------------


def test_get_api_key_prefers_environment_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("FRED_API_KEY = from-file\n")
    monkeypatch.setattr(data, "ENV_FILE", env_file)
    monkeypatch.setenv("FRED_API_KEY", "from-env")

    assert data.get_api_key() == "from-env"


def test_get_api_key_falls_back_to_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("FRED_API_KEY = from-file\n")  # spaces around "=" are fine
    monkeypatch.setattr(data, "ENV_FILE", env_file)
    monkeypatch.delenv("FRED_API_KEY", raising=False)

    assert data.get_api_key() == "from-file"


def test_get_api_key_returns_none_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data, "ENV_FILE", tmp_path / "no-such.env")
    monkeypatch.delenv("FRED_API_KEY", raising=False)

    assert data.get_api_key() is None


# --- Errors never leak the key ----------------------------------------------------


def test_connection_error_does_not_leak_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_get(url: str, **kwargs: Any) -> None:
        # requests really does put the full URL, key included, in this message.
        raise requests.ConnectionError(f"Max retries exceeded with url: ?api_key={FAKE_KEY}")

    monkeypatch.setattr(data.requests, "get", broken_get)

    with pytest.raises(data.FredDataError) as caught:
        data.download_from_api(FAKE_KEY)

    assert FAKE_KEY not in str(caught.value)
    assert caught.value.__suppress_context__  # the original error isn't printed


def test_bad_key_shows_fred_message_but_not_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"error_code": 400, "error_message": "The value for variable api_key is not registered."}
    monkeypatch.setattr(data.requests, "get", lambda url, **kwargs: FakeResponse(400, body))

    with pytest.raises(data.FredDataError, match="not registered") as caught:
        data.download_from_api(FAKE_KEY)

    assert "HTTP 400" in str(caught.value)
    assert FAKE_KEY not in str(caught.value)
