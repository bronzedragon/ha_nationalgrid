"""Exercise AMI backfill and provisional reconciliation with HA's recorder."""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from homeassistant.components.recorder import get_instance
from homeassistant.components.recorder.statistics import (
    async_add_external_statistics,
    statistics_during_period,
)

from custom_components.national_grid_us.coordinator import MeterData
from custom_components.national_grid_us.statistics import (
    _build_statistic_metadata,
    async_import_meter_statistics,
)

from .test_ami_estimated_cost import BILLS
from .test_statistics import _make_coordinator_data

ACCOUNT = "acct1"
SERVICE = "sp1"
KEY = f"{ACCOUNT}_{SERVICE}"
PREFIX = f"national_grid_us:{KEY}_electric"
USAGE = f"{PREFIX}_hourly_usage"
COST = f"{PREFIX}_hourly_cost"
INTERVAL = f"{PREFIX}_interval_usage"
INTERVAL_COST = f"{PREFIX}_interval_cost"


def _hour(hour: int) -> datetime:
    return datetime(2026, 12, 2, hour, tzinfo=UTC)


async def _read(hass):
    recorder = get_instance(hass)
    await recorder.async_block_till_done()
    return await recorder.async_add_executor_job(
        statistics_during_period,
        hass,
        datetime(2026, 11, 1, tzinfo=UTC),
        datetime(2026, 12, 3, tzinfo=UTC),
        {USAGE, COST, INTERVAL, INTERVAL_COST},
        "hour",
        None,
        {"state", "sum"},
    )


@pytest.mark.parametrize("drop_cached_interval", [False, True])
async def test_meter_refresh_backfills_cost_and_reconciles(
    hass, drop_cached_interval
) -> None:
    """Archives survive short fetches; overlapping provisional hours move once."""
    archive = datetime(2026, 11, 30, 10, tzinfo=UTC)
    async_add_external_statistics(
        hass,
        _build_statistic_metadata(USAGE, "Meter usage", "kWh", "energy"),
        [
            {"start": archive, "state": 2.0, "sum": 2.0},
            {"start": _hour(9), "state": 1.0, "sum": 3.0},
        ],
    )
    await get_instance(hass).async_block_till_done()

    data = _make_coordinator_data(
        ami_usages={KEY: [{"date": _hour(9).isoformat(), "quantity": 1.0}]},
        meters={
            KEY: MeterData(
                account_id=ACCOUNT,
                meter={
                    "fuelType": "Electric",
                    "servicePointNumber": SERVICE,
                    "hasAmiSmartMeter": True,
                },
                billing_account={"billingAccountId": ACCOUNT},
            )
        },
    )
    data.electric_bill_history[ACCOUNT] = BILLS
    data.interval_reads[KEY] = [
        {"startTime": _hour(10).isoformat(), "value": 4.0},
        {"startTime": _hour(11).isoformat(), "value": 3.0},
    ]
    coordinator = SimpleNamespace(data=data)

    await async_import_meter_statistics(hass, coordinator, KEY, force_import_all=True)
    before = await _read(hass)
    assert [r["start"] for r in before[USAGE]] == [
        archive.timestamp(), _hour(9).timestamp()
    ]
    assert before[USAGE][-1]["sum"] == pytest.approx(3.0)
    assert before[COST][-1]["sum"] == pytest.approx(0.675)
    assert before[INTERVAL_COST][-1]["sum"] == pytest.approx(1.575)

    # Utility verifies 10:00 at a different quantity, and the older archive
    # remains outside the available API window.
    data.ami_usages[KEY] = [{"date": _hour(10).isoformat(), "quantity": 5.0}]
    if drop_cached_interval:
        data.interval_reads.clear()
    await async_import_meter_statistics(hass, coordinator, KEY, force_import_all=True)
    after = await _read(hass)
    assert after[USAGE][-1]["sum"] == pytest.approx(8.0)
    assert after[COST][-1]["sum"] == pytest.approx(1.8)
    assert [r["start"] for r in after[INTERVAL]] == [_hour(11).timestamp()]
    assert after[INTERVAL_COST][-1]["sum"] == pytest.approx(0.675)

    await async_import_meter_statistics(hass, coordinator, KEY, force_import_all=True)
    assert await _read(hass) == after
