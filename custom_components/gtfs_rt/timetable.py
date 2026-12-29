"""Add departures from the static schedule to the live departures.

Like feed.py, this module doesn't import Home Assistant. A trip that has no live
time is listed at its scheduled time, unless it has probably passed already.
Vehicles often run before their scheduled time, and a trip leaves the feed once
it has passed a stop. So the feed alone can not say whether a trip that is not
listed is still to come.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta

from .feed import Departure, TripState, to_datetime
from .schedule import Schedule

# A trip that leaves the feed when its last live time was this close is
# assumed to have passed the stop. With a longer time left, it is more likely
# that the feed lost the trip, and the scheduled time is shown.
IMMINENT = timedelta(minutes=3)
# How long a trip is remembered after its last live time.
FORGET_AFTER = timedelta(minutes=30)


@dataclass(frozen=True, slots=True)
class _Sighting:
    time: datetime  # the live time that was predicted
    seen_at: datetime  # when it was predicted


class ScheduledDepartures:
    """Remember the trips seen live, and list the others at their scheduled time."""

    def __init__(self) -> None:
        self._sightings: dict[tuple[str, str], _Sighting] = {}

    def observe(
        self,
        live: Mapping[str, list[Departure]],
        stop_ids: Collection[str],
        now: datetime,
    ) -> None:
        """Remember the live times of one poll of the feed."""
        for stop_id in stop_ids:
            for departure in live.get(stop_id, ()):
                if departure.realtime:
                    self._sightings[(departure.trip_id, stop_id)] = _Sighting(
                        departure.time, now
                    )
        self._sightings = {
            key: sighting
            for key, sighting in self._sightings.items()
            if sighting.time > now - FORGET_AFTER
        }

    def merge(
        self,
        live: Mapping[str, list[Departure]],
        states: Mapping[str, TripState],
        schedule: Schedule,
        stop_ids: Collection[str],
        now: datetime,
        horizon: timedelta,
    ) -> dict[str, list[Departure]]:
        """Return the live departures with the scheduled ones added, soonest first."""
        merged: defaultdict[str, list[Departure]] = defaultdict(list)
        for stop_id, departures in live.items():
            merged[stop_id].extend(departures)
        listed = {
            (departure.trip_id, stop_id)
            for stop_id, departures in live.items()
            for departure in departures
        }
        for entry in schedule.timetable(now, horizon):
            key = (entry.trip_id, entry.stop_id)
            if (
                entry.stop_id not in stop_ids
                or key in listed
                or self._passed(entry.trip_id, entry.stop_id, entry.sequence, states)
            ):
                continue
            when = to_datetime(int(entry.timestamp))
            if when is None:
                continue
            merged[entry.stop_id].append(
                Departure(
                    route_id=entry.route_id,
                    trip_id=entry.trip_id,
                    time=when,
                    direction_id=entry.direction_id,
                    realtime=False,
                    scheduled_time=when,
                )
            )
        for departures in merged.values():
            departures.sort(key=lambda departure: departure.time)
        return dict(merged)

    def _passed(
        self,
        trip_id: str,
        stop_id: str,
        sequence: int,
        states: Mapping[str, TripState],
    ) -> bool:
        """Return True if the trip is canceled, or has probably passed the stop."""
        if (state := states.get(trip_id)) is not None:
            if state.canceled:
                return True
            if state.first_sequence is not None and state.first_sequence >= sequence:
                return True
        sighting = self._sightings.get((trip_id, stop_id))
        return sighting is not None and sighting.time - sighting.seen_at <= IMMINENT
