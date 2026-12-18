"""Tests for verified AMI estimated cost statistics."""

from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, patch

import pytest

from custom_components.national_grid_us.statistics import (
    _electric_rate_at,
    _electric_rate_history,
    _import_interval_stats_electric,
    _import_verified_cost,
    _merge_usage_rows,
    _reconcile_cost_rows,
)

BILLS = [
    {"readDate": "2026-12-01", "totalKwh": 0, "totalCharges": 33.04},
    {"readDate": "2026-11-01", "totalKwh": 100, "totalCharges": 30},
    {"readDate": "2026-10-01", "totalKwh": 200, "totalCharges": 40},
    {"readDate": "2026-09-01", "totalKwh": 100, "totalCharges": 20},
    {"readDate": "2026-08-01", "totalKwh": 100, "totalCharges": 10},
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


def _at(hour: int, *, day: int = 2, month: int = 12) -> float:
    return datetime(2026, month, day, hour, tzinfo=UTC).timestamp()


def _stored(rows):
    return [
        {"start": row["start"].timestamp(), "state": row["state"], "sum": row["sum"]}
        for row in rows
    ]


def test_reconcile_gaps_and_correct_cumulative_tail() -> None:
    """Backfill an older missing cost and propagate corrections through the tail."""
    usage = [
        {"start": _at(9), "state": 2.0},
        {"start": _at(10), "state": 1.0},
        {"start": _at(11), "state": 4.0},
    ]
    existing = [
        {"start": _at(10), "state": 0.45, "sum": 0.45},
        {"start": _at(11), "state": 0.9, "sum": 1.35},
        # The raw source is no longer present for this previously priced hour.
        {"start": _at(12), "state": 0.3, "sum": 1.65},
    ]
    history = _electric_rate_history(BILLS)
    rows = _reconcile_cost_rows(usage, existing, history)
    assert [row["state"] for row in rows] == pytest.approx([0.45, 0.225, 0.9, 0.3])
    assert [row["sum"] for row in rows] == pytest.approx([0.45, 0.675, 1.575, 1.875])
    assert not _reconcile_cost_rows(usage, _stored(rows), history)

    usage[2]["state"] = 5.0
    corrected = _reconcile_cost_rows(usage, _stored(rows), history)
    assert [row["start"].timestamp() for row in corrected] == [_at(11), _at(12)]
    assert corrected[-1]["sum"] == pytest.approx(2.1)


def test_reconcile_missing_rate_retains_prior_cost() -> None:
    """Don't invent prices for old hours when only recent bills are available."""
    usage = [
        {"start": _at(9, month=7), "state": 2.0},
        {"start": _at(10, month=7), "state": 1.0},
        {"start": _at(10), "state": 4.0},
    ]
    existing = [{"start": _at(10, month=7), "state": 0.2, "sum": 0.2}]
    rows = _reconcile_cost_rows(usage, existing, _electric_rate_history(BILLS))
    assert len(rows) == 1
    assert rows[0]["start"].timestamp() == _at(10)
    assert rows[0]["sum"] == pytest.approx(1.1)


def test_usage_rewrite_keeps_unfetched_tail() -> None:
    """A narrow full refresh retains missing hours and rebalances the tail."""
    earliest = datetime.fromtimestamp(_at(9), UTC)
    incoming = [{"start": earliest, "state": 2.0, "sum": 12.0}]
    existing = [
        {"start": _at(9), "state": 7.0, "sum": 17.0},
        {"start": _at(10), "state": 3.0, "sum": 20.0},
    ]
    rows = _merge_usage_rows(incoming, existing, earliest, 10.0)
    assert [row["sum"] for row in rows] == pytest.approx([12.0, 15.0])


@patch("custom_components.national_grid_us.statistics.async_add_external_statistics")
@patch("custom_components.national_grid_us.statistics.get_instance")
async def test_verified_cost_reads_retained_statistics(mock_recorder, mock_add, hass) -> None:
    """Read canonical recorder hourly states (including archived usage)."""
    usage_id = "national_grid_us:acct1_200_electric_hourly_usage"
    cost_id = "national_grid_us:acct1_200_electric_hourly_cost"
    recorder = mock_recorder.return_value
    recorder.async_block_till_done = AsyncMock()
    recorder.async_add_executor_job = AsyncMock(return_value={
        usage_id: [
            {"start": _at(9, month=11), "state": 2.0, "sum": 100.0},
            {"start": _at(11), "state": 4.0, "sum": 104.0},
        ]
    })
    await _import_verified_cost(hass, "200", "acct1", BILLS)
    recorder.async_block_till_done.assert_awaited_once()
    _, metadata, stats = mock_add.call_args.args
    assert metadata["statistic_id"] == cost_id
    assert metadata["unit_of_measurement"] is None
    assert [row["state"] for row in stats] == pytest.approx([0.45, 0.9])
    assert stats[-1]["sum"] == pytest.approx(1.35)

    mock_add.reset_mock()
    recorder.async_add_executor_job.return_value[cost_id] = _stored(stats)
    await _import_verified_cost(hass, "200", "acct1", BILLS)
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
