"""Tests for verified AMI estimated cost statistics."""

from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, patch

import pytest

from custom_components.national_grid_us.statistics import (
    _electric_rate_at,
    _electric_rate_history,
    _import_verified_cost,
)

BILLS = [
    {"readDate": "2026-12-01", "totalKwh": 0, "totalCharges": 33.04},
    {"readDate": "2026-11-01", "totalKwh": 100, "totalCharges": 30},
    {"readDate": "2026-10-01", "totalKwh": 200, "totalCharges": 40},
    {"readDate": "2026-09-01", "totalKwh": 100, "totalCharges": 20},
    {"readDate": "2026-08-01", "totalKwh": 100, "totalCharges": 10},
]
READINGS = [
    {"date": "2026-12-02T10:00:00Z", "quantity": 1.5},
    {"date": "2026-12-02T10:15:00Z", "quantity": 0.5},
    {"date": "2026-12-02T10:30:00Z", "quantity": -3.0},
    {"date": "2026-12-02T11:00:00Z", "quantity": 4.0},
]


def test_dated_weighted_rates() -> None:
    """Use at most three completed nonzero bills; never use future rates."""
    history = _electric_rate_history(BILLS)
    assert _electric_rate_at(history, date(2026, 7, 1)) is None
    assert _electric_rate_at(history, date(2026, 8, 2)) == 0.1
    assert _electric_rate_at(history, date(2026, 10, 2)) == 0.175
    assert _electric_rate_at(history, date(2026, 12, 2)) == 0.225


def test_invalid_bills() -> None:
    """Malformed and nonfinite values cannot yield a price."""
    assert not _electric_rate_history([
        {"readDate": "2026-12-01", "totalKwh": 100, "totalCharges": None},
        {"readDate": "2026-12-01", "totalKwh": "nan", "totalCharges": 20},
        {"readDate": "2026-12-01", "totalKwh": 100, "totalCharges": -20},
    ])


@patch("custom_components.national_grid_us.statistics.async_add_external_statistics")
@patch("custom_components.national_grid_us.statistics._get_sum_before", new_callable=AsyncMock)
@patch("custom_components.national_grid_us.statistics._get_last_statistic_start", new_callable=AsyncMock)
async def test_verified_cost(mock_last, mock_before, mock_add, hass) -> None:
    """Import hourly consumption only, continuing the cumulative cost."""
    mock_last.return_value = 0.0
    mock_before.return_value = 10.0
    await _import_verified_cost(hass, "200", "acct1", READINGS, BILLS, rewrite=True)
    _, metadata, stats = mock_add.call_args.args
    assert metadata["statistic_id"] == "national_grid_us:acct1_200_electric_hourly_cost"
    assert metadata["unit_of_measurement"] is None
    assert stats[0]["start"] == datetime(2026, 12, 2, 10, tzinfo=UTC)
    assert stats[0]["state"] == pytest.approx(0.45)
    assert stats[0]["sum"] == pytest.approx(10.45)
    assert stats[1]["sum"] == pytest.approx(11.35)

    mock_add.reset_mock()
    mock_last.return_value = datetime(2026, 12, 2, 11, tzinfo=UTC).timestamp()
    await _import_verified_cost(hass, "200", "acct1", READINGS, BILLS, rewrite=False)
    mock_add.assert_not_called()


@patch("custom_components.national_grid_us.statistics.async_add_external_statistics")
@patch("custom_components.national_grid_us.statistics._get_last_statistic_start", new_callable=AsyncMock)
async def test_no_truncated_rewrite(mock_last, mock_add, hass) -> None:
    """Do not change historical sums if the API window ends before the stored tail."""
    mock_last.return_value = datetime(2026, 12, 3, tzinfo=UTC).timestamp()
    await _import_verified_cost(hass, "200", "acct1", READINGS, BILLS, rewrite=True)
    mock_add.assert_not_called()
