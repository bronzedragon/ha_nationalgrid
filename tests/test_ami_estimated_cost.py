"""Tests for verified AMI estimated cost statistics."""

from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, patch

import pytest

from custom_components.national_grid_us.statistics import (
    _electric_rate_at,
    _electric_rate_history,
    _import_interval_stats_electric,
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


@patch("custom_components.national_grid_us.statistics.async_add_external_statistics")
@patch("custom_components.national_grid_us.statistics.get_instance")
@patch(
    "custom_components.national_grid_us.statistics._get_last_statistic_start",
    new_callable=AsyncMock,
)
async def test_provisional_cost_tracks_usage_cutoff(
    mock_last, mock_recorder, mock_add, hass
) -> None:
    """Rebuild cost with usage; advancing verified coverage removes old costs."""
    reads = [
        {"startTime": "2026-12-02T09:00:00Z", "value": 8.0},
        {"startTime": "2026-12-02T10:00:00Z", "value": 1.5},
        {"startTime": "2026-12-02T10:15:00Z", "value": 0.5},
        {"startTime": "2026-12-02T10:30:00Z", "value": -3.0},
        {"startTime": "2026-12-02T11:00:00Z", "value": 4.0},
    ]
    usage_id = "national_grid_us:acct1_200_electric_interval_usage"
    cost_id = "national_grid_us:acct1_200_electric_interval_cost"

    def cost_rows():
        return next(
            call.args[2]
            for call in mock_add.call_args_list
            if call.args[1]["statistic_id"] == cost_id
        )

    mock_last.return_value = datetime(2026, 12, 2, 9, tzinfo=UTC).timestamp()
    await _import_interval_stats_electric(
        hass, "200", "acct1", reads, bill_history=BILLS
    )
    mock_recorder.return_value.async_clear_statistics.assert_any_call(
        [usage_id, cost_id]
    )
    rows = cost_rows()
    assert [row["state"] for row in rows] == pytest.approx([0.45, 0.9])
    assert rows[-1]["sum"] == pytest.approx(1.35)

    # Repeat the same window, then advance AMI coverage by one hour.
    mock_add.reset_mock()
    await _import_interval_stats_electric(
        hass, "200", "acct1", reads, bill_history=BILLS
    )
    assert cost_rows() == rows
    mock_add.reset_mock()
    mock_last.return_value = datetime(2026, 12, 2, 10, tzinfo=UTC).timestamp()
    await _import_interval_stats_electric(
        hass, "200", "acct1", reads, bill_history=BILLS
    )
    assert len(cost_rows()) == 1
    assert cost_rows()[0]["start"] == datetime(2026, 12, 2, 11, tzinfo=UTC)
    assert cost_rows()[0]["sum"] == pytest.approx(0.9)

    # No remaining provisional usage: clear both series and write no cost.
    mock_add.reset_mock()
    mock_recorder.return_value.async_clear_statistics.reset_mock()
    mock_last.return_value = datetime(2026, 12, 2, 11, tzinfo=UTC).timestamp()
    await _import_interval_stats_electric(
        hass, "200", "acct1", reads, bill_history=BILLS
    )
    mock_recorder.return_value.async_clear_statistics.assert_any_call(
        [usage_id, cost_id]
    )
    mock_add.assert_not_called()


@patch("custom_components.national_grid_us.statistics.async_add_external_statistics")
@patch("custom_components.national_grid_us.statistics.get_instance")
@patch(
    "custom_components.national_grid_us.statistics._get_last_statistic_start",
    new_callable=AsyncMock,
)
async def test_provisional_cost_missing_rate(
    mock_last, mock_recorder, mock_add, hass
) -> None:
    """Missing bill history clears stale cost without inventing a zero price."""
    mock_last.return_value = datetime(2026, 12, 2, 9, tzinfo=UTC).timestamp()
    await _import_interval_stats_electric(
        hass,
        "200",
        "acct1",
        [{"startTime": "2026-12-02T10:00:00Z", "value": 1.0}],
        bill_history=[],
    )
    mock_recorder.return_value.async_clear_statistics.assert_called_once_with([
        "national_grid_us:acct1_200_electric_interval_usage",
        "national_grid_us:acct1_200_electric_interval_cost",
    ])
    assert mock_add.call_count == 1
    assert mock_add.call_args.args[1]["statistic_id"].endswith("_interval_usage")
