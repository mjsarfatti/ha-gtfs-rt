"""Tests for scheduled departures: service days, merging and passed trips."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import io

from freezegun.api import FrozenDateTimeFactory
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.test_util.aiohttp import (
    AiohttpClientMocker,
)

from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import HomeAssistant

from custom_components.gtfs_rt.const import DOMAIN
from custom_components.gtfs_rt.feed import (
    Departure,
    FeedFetchError,
    TripState,
    build_departures,
    trip_states,
)
from custom_components.gtfs_rt.schedule import Schedule, load_schedule
from custom_components.gtfs_rt.timetable import IMMINENT, ScheduledDepartures

from .common import (
    NOW,
    SCHEDULE_URL,
    TRIP_URL,
    add_trip,
    advance_time,
    make_feed,
    make_schedule,
)

CALENDAR_HEADER = (
    "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,"
    "start_date,end_date\n"
)
# NOW is Thursday, January 15, 2026.
WEEKDAYS = f"{CALENDAR_HEADER}weekday,1,1,1,1,1,0,0,20260101,20261231\n"
HORIZON = timedelta(hours=3)


def schedule(**files: str) -> Schedule:
    files.setdefault("calendar", WEEKDAYS)
    return load_schedule(io.BytesIO(make_schedule(**files)), ["A", "B", "C"])


def listed(
    merged: dict[str, list[Departure]], stop_id: str = "B"
) -> list[tuple[str, bool, float]]:
    """Return trip, realtime and minutes after NOW for each departure."""
    return [
        (d.trip_id, d.realtime, (d.time - NOW).total_seconds() / 60)
        for d in merged.get(stop_id, ())
    ]


def merge(
    static: Schedule,
    live: dict[str, list[Departure]] | None = None,
    states: dict[str, TripState] | None = None,
    *,
    tracker: ScheduledDepartures | None = None,
    now: datetime = NOW,
) -> dict[str, list[Departure]]:
    return (tracker or ScheduledDepartures()).merge(
        live or {}, states or {}, static, {"A", "B", "C"}, now, HORIZON
    )


def live_departure(trip_id: str, minutes: float) -> Departure:
    return Departure(
        route_id="100",
        trip_id=trip_id,
        time=NOW + timedelta(minutes=minutes),
        scheduled_time=NOW + timedelta(minutes=10),
    )


def test_trip_without_live_data_is_listed_at_its_scheduled_time() -> None:
    merged = merge(schedule())

    assert listed(merged) == [("t", False, 10)]
    scheduled = merged["B"][0]
    assert (scheduled.route_id, scheduled.direction_id) == ("100", 1)
    assert scheduled.scheduled_time == scheduled.time


def test_live_departure_replaces_the_scheduled_one() -> None:
    merged = merge(schedule(), {"B": [live_departure("t", 4)]})

    assert listed(merged) == [("t", True, 4)]


def test_live_and_scheduled_departures_are_sorted_together() -> None:
    static = schedule(
        trips="route_id,service_id,trip_id,direction_id\n100,weekday,t,1\n100,weekday,u,1\n",
        stop_times=(
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "t,12:10:00,12:10:00,B,1\nu,12:20:00,12:20:00,B,1\n"
        ),
    )

    merged = merge(static, {"B": [live_departure("t", 14)]})

    assert listed(merged) == [("t", True, 14), ("u", False, 20)]


def test_trips_beyond_the_horizon_are_left_out() -> None:
    static = schedule(
        stop_times=(
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "t,15:01:00,15:01:00,B,1\n"
        )
    )

    assert merge(static) == {}


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({}, [("t", False, 10)]),
        # Removed for a holiday.
        (
            {"calendar_dates": "service_id,date,exception_type\nweekday,20260115,2\n"},
            [],
        ),
        # A service that only runs on one extra day.
        (
            {
                "calendar": CALENDAR_HEADER,
                "trips": "route_id,service_id,trip_id\n100,extra,t\n",
                "calendar_dates": "service_id,date,exception_type\nextra,20260115,1\n",
            },
            [("t", False, 10)],
        ),
        # Not yet started.
        (
            {"calendar": f"{CALENDAR_HEADER}weekday,1,1,1,1,1,1,1,20260116,20261231\n"},
            [],
        ),
        # Runs on other days of the week.
        (
            {"calendar": f"{CALENDAR_HEADER}weekday,0,0,0,0,0,1,1,20260101,20261231\n"},
            [],
        ),
    ],
)
def test_service_days(
    files: dict[str, str], expected: list[tuple[str, bool, float]]
) -> None:
    assert listed(merge(schedule(**files))) == expected


def test_schedule_without_a_calendar_lists_nothing() -> None:
    """It is not known on which days the trips run."""
    static = load_schedule(io.BytesIO(make_schedule()), ["A", "B", "C"])

    assert static.services == {}
    assert merge(static) == {}


def test_trip_after_midnight_belongs_to_the_day_before() -> None:
    static = schedule(
        stop_times=(
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "t,24:30:00,24:30:00,B,1\n"
        ),
        # Only runs on Thursdays.
        calendar=f"{CALENDAR_HEADER}weekday,0,0,0,1,0,0,0,20260101,20261231\n",
    )
    # 00:10 in New York on Friday the 16th.
    now = datetime(2026, 1, 16, 5, 10, tzinfo=UTC)

    merged = merge(static, now=now)

    assert [(d.trip_id, d.time - now) for d in merged["B"]] == [
        ("t", timedelta(minutes=20))
    ]


def test_trip_that_left_the_feed_just_before_the_bus_is_due_has_passed() -> None:
    static = schedule()
    tracker = ScheduledDepartures()
    # The bus was due in 2 minutes at the last poll, 8 minutes before its time.
    earlier = NOW - timedelta(minutes=1)
    tracker.observe({"B": [live_departure("t", 1)]}, {"B"}, earlier)

    assert listed(merge(static, tracker=tracker)) == []


def test_trip_that_left_the_feed_far_from_the_stop_is_listed() -> None:
    static = schedule()
    tracker = ScheduledDepartures()
    far = IMMINENT + timedelta(minutes=1)
    tracker.observe(
        {"B": [live_departure("t", 4 + far.total_seconds() / 60)]}, {"B"}, NOW
    )

    assert listed(merge(static, tracker=tracker)) == [("t", False, 10)]


def test_live_data_wins_over_a_remembered_pass() -> None:
    tracker = ScheduledDepartures()
    tracker.observe({"B": [live_departure("t", 1)]}, {"B"}, NOW)

    merged = merge(schedule(), {"B": [live_departure("t", 3)]}, tracker=tracker)

    assert listed(merged) == [("t", True, 3)]


def test_sightings_are_forgotten() -> None:
    static = schedule()
    tracker = ScheduledDepartures()
    tracker.observe(
        {"B": [live_departure("t", -9)]}, {"B"}, NOW - timedelta(minutes=10)
    )
    assert listed(merge(static, tracker=tracker)) == []

    tracker.observe({}, {"B"}, NOW + timedelta(hours=1))
    assert listed(merge(static, tracker=tracker, now=NOW)) == [("t", False, 10)]


def test_canceled_trip_is_not_listed() -> None:
    states = {"t": TripState(canceled=True, first_sequence=None)}

    assert merge(schedule(), states=states) == {}


@pytest.mark.parametrize(
    ("first_sequence", "passed"),
    [(1, False), (2, True), (3, True), (None, False)],
)
def test_trip_that_is_listed_from_a_later_stop_has_passed(
    first_sequence: int | None, passed: bool
) -> None:
    """Stops that were passed leave the feed; stop B has sequence 2."""
    states = {"t": TripState(canceled=False, first_sequence=first_sequence)}

    assert listed(merge(schedule(), states=states)) == (
        [] if passed else [("t", False, 10)]
    )


def test_trip_states() -> None:
    feed = make_feed()
    add_trip(feed, "a").stop_time_update.add(stop_sequence=4)
    add_trip(feed, "b").trip.schedule_relationship = 3  # CANCELED

    assert trip_states(feed) == {
        "a": TripState(canceled=False, first_sequence=4),
        "b": TripState(canceled=True, first_sequence=None),
    }


def test_live_departures_know_their_scheduled_time() -> None:
    feed = make_feed()
    add_trip(feed, "t", stops={"B": 13})

    departures = build_departures(feed, None, NOW, schedule())

    assert departures["B"][0].scheduled_time == NOW + timedelta(minutes=10)


async def test_sensor_lists_live_and_scheduled_departures(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    freezer: FrozenDateTimeFactory,
    new_york: None,
) -> None:
    """The feed going down leaves the schedule; only opted-in sensors use it."""
    static = make_schedule(
        calendar=WEEKDAYS,
        trips="route_id,service_id,trip_id,direction_id\n100,weekday,t,1\n100,weekday,u,1\n",
        stop_times=(
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "t,12:05:00,12:05:00,B,1\nu,12:30:00,12:30:00,B,1\n"
        ),
    )
    feed = make_feed()
    add_trip(feed, "t", stops={"B": 7})
    aioclient_mock.get(SCHEDULE_URL, content=static)
    aioclient_mock.get(TRIP_URL, content=feed.SerializeToString())
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={
            "trip_update_url": TRIP_URL,
            "static_gtfs_url": SCHEDULE_URL,
            "headers": {},
        },
        subentries_data=[
            ConfigSubentryData(
                data={"stopid": "B", "include_scheduled": True},
                subentry_type="departure",
                title="With schedule",
                unique_id="|B|1",
            ),
            ConfigSubentryData(
                data={"stopid": "B"},
                subentry_type="departure",
                title="Live only",
                unique_id="|B",
            ),
        ],
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)

    both = hass.states.get("sensor.with_schedule")
    assert both.state == "7"
    assert both.attributes["realtime"] is True
    assert both.attributes["next_up_realtime"] is False
    assert both.attributes["Next bus due in"] == 30
    assert [
        (d["trip_id"], d["realtime"], d["due_in"], d.get("delay"))
        for d in both.attributes["departures"]
    ] == [("t", True, 7, 2), ("u", False, 30, None)]
    assert both.attributes["departures"][1]["scheduled_time"].endswith("-05:00")
    live_only = hass.states.get("sensor.live_only")
    assert live_only.state == "7"
    assert "realtime" not in live_only.attributes
    assert len(live_only.attributes["departures"]) == 1

    # The feed goes down 90 seconds later: the live time is still fresh.
    aioclient_mock.clear_requests()
    aioclient_mock.get(TRIP_URL, exc=FeedFetchError("down"))
    await advance_time(hass, freezer, 90)
    assert hass.states.get("sensor.with_schedule").state == "5"
    assert hass.states.get("sensor.live_only").state == "unavailable"

    # Three minutes after the last good poll the live time is dropped. The trip
    # was not close to the stop, so it comes back at its scheduled time.
    await advance_time(hass, freezer, 90)
    both = hass.states.get("sensor.with_schedule")
    assert both.state == "2"
    assert both.attributes["realtime"] is False
    assert both.attributes["live_feed"] is False
    assert [d["trip_id"] for d in both.attributes["departures"]] == ["t", "u"]
    assert hass.states.get("sensor.live_only").state == "unavailable"

    # The feed is back.
    aioclient_mock.clear_requests()
    aioclient_mock.get(TRIP_URL, content=feed.SerializeToString())
    await advance_time(hass, freezer, 60)
    assert hass.states.get("sensor.with_schedule").attributes["live_feed"] is True
    assert hass.states.get("sensor.live_only").state != "unavailable"
