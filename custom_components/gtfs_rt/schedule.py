"""Read the parts of a static GTFS schedule that realtime feeds leave out.

Like feed.py, this module doesn't import Home Assistant. A schedule can hold
millions of stop times, so the file is streamed and only the rows for the
configured stops are kept.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping
import csv
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
import io
import tempfile
from typing import IO
import zipfile
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import aiohttp
from yarl import URL

from .feed import InvalidFeedError, request

DOWNLOAD_TIMEOUT = aiohttp.ClientTimeout(total=600, sock_read=30)
_CHUNK_SIZE = 1024 * 1024
_REQUIRED_FILES = ("agency.txt", "stop_times.txt", "trips.txt")


@dataclass(frozen=True, slots=True)
class ScheduledStop:
    """One scheduled stop of a trip; times are seconds into the service day."""

    stop_id: str
    sequence: int
    arrival: int
    departure: int


@dataclass(frozen=True, slots=True)
class ScheduledTrip:
    """A scheduled trip, with only the stops that were asked for."""

    route_id: str
    direction_id: int | None
    stops: tuple[ScheduledStop, ...]
    # Arrival and departure times of the stops before the last of `stops`, by
    # stop sequence. With them, a time in the feed gives a delay.
    earlier: Mapping[int, tuple[int, int]]
    # The service (calendar entry) that says on which days the trip runs.
    service_id: str = ""


@dataclass(frozen=True, slots=True)
class Service:
    """The days on which a service runs, as in calendar.txt and calendar_dates.txt."""

    weekdays: frozenset[int] = frozenset()
    start: date | None = None
    end: date | None = None
    added: frozenset[date] = frozenset()
    removed: frozenset[date] = frozenset()

    def runs_on(self, day: date) -> bool:
        """Return True if the service runs on `day`."""
        if day in self.removed:
            return False
        if day in self.added:
            return True
        return (
            self.start is not None
            and self.end is not None
            and self.start <= day <= self.end
            and day.weekday() in self.weekdays
        )


@dataclass(frozen=True, slots=True)
class TimetableEntry:
    """One scheduled call of a trip at a stop, on one service day."""

    trip_id: str
    stop_id: str
    sequence: int
    route_id: str
    direction_id: int | None
    timestamp: float


@dataclass(frozen=True, slots=True)
class Schedule:
    """The trips that serve a set of stops."""

    timezone: ZoneInfo
    trips: Mapping[str, ScheduledTrip]
    # The station each stop is a platform of, and the directions it is served in.
    stations: Mapping[str, str]
    directions: Mapping[str, frozenset[int]]
    # By service ID. Empty if the schedule has neither calendar.txt nor
    # calendar_dates.txt, and then nothing is known about which days trips run.
    services: Mapping[str, Service] = field(default_factory=dict)

    def timetable(self, now: datetime, horizon: timedelta) -> Iterator[TimetableEntry]:
        """Yield the calls scheduled between now and now + `horizon`.

        Trips of the day before count too: their times can pass 24:00:00.
        """
        today = now.astimezone(self.timezone).date()
        days = [today + timedelta(days=offset) for offset in (-1, 0, 1)]
        starts = {day: self._day_start(day) for day in days}
        first, last = now.timestamp(), (now + horizon).timestamp()
        for trip_id, trip in self.trips.items():
            service = self.services.get(trip.service_id)
            if service is None:
                continue
            running = [day for day in days if service.runs_on(day)]
            for stop in trip.stops:
                for day in running:
                    timestamp = starts[day] + stop.arrival
                    if first < timestamp <= last:
                        yield TimetableEntry(
                            trip_id=trip_id,
                            stop_id=stop.stop_id,
                            sequence=stop.sequence,
                            route_id=trip.route_id,
                            direction_id=trip.direction_id,
                            timestamp=timestamp,
                        )

    def timestamp(self, seconds: int, start_date: str, now: datetime) -> float:
        """Return the POSIX time of a scheduled time on a trip's service day.

        Without a start date, the service day that puts it closest to now is used.
        """
        try:
            days = [datetime.strptime(start_date, "%Y%m%d").date()]
        except ValueError:
            today = now.astimezone(self.timezone).date()
            days = [today + timedelta(days=offset) for offset in (-1, 0, 1)]
        return min(
            (self._day_start(day) + seconds for day in days),
            key=lambda timestamp: abs(timestamp - now.timestamp()),
        )

    def _day_start(self, day: date) -> float:
        # GTFS counts from "noon minus 12 hours", which isn't midnight on days
        # when the clocks change.
        noon = datetime.combine(day, time(12), self.timezone)
        return (noon.astimezone(UTC) - timedelta(hours=12)).timestamp()


def schedule_headers(
    schedule_url: str, feed_url: str, headers: Mapping[str, str]
) -> Mapping[str, str]:
    """Return the feed's headers if the schedule is on the same host.

    Schedules are often on a public file host, which shouldn't be sent the
    agency's API key (and may reject the request because of it).
    """
    return headers if URL(schedule_url).host == URL(feed_url).host else {}


async def async_download(
    session: aiohttp.ClientSession, url: str, headers: Mapping[str, str]
) -> IO[bytes]:
    """Download a schedule to a temporary file. The caller must close it."""
    file: IO[bytes] = await asyncio.to_thread(tempfile.TemporaryFile)
    try:
        async with request(session, url, headers, DOWNLOAD_TIMEOUT) as response:
            async for chunk in response.content.iter_chunked(_CHUNK_SIZE):
                await asyncio.to_thread(file.write, chunk)
    except BaseException:
        file.close()
        raise
    return file


def check_schedule(file: IO[bytes]) -> None:
    """Raise InvalidFeedError if the file isn't a static GTFS schedule."""
    with file:
        _open_zip(file).close()


def load_schedule(file: IO[bytes], stop_ids: Collection[str]) -> Schedule:
    """Read the trips serving `stop_ids`, and close the file."""
    try:
        with file, _open_zip(file) as archive:
            return _load(archive, frozenset(stop_ids))
    except (
        csv.Error,
        StopIteration,
        ValueError,
        ZoneInfoNotFoundError,
        zipfile.BadZipFile,
    ) as err:
        raise InvalidFeedError(
            f"the static GTFS schedule could not be read ({type(err).__name__}: {err})"
        ) from err


def _open_zip(file: IO[bytes]) -> zipfile.ZipFile:
    try:
        archive = zipfile.ZipFile(file)
    except zipfile.BadZipFile as err:
        raise InvalidFeedError("the static GTFS URL did not return a ZIP file") from err
    names = archive.namelist()
    if missing := [name for name in _REQUIRED_FILES if name not in names]:
        archive.close()
        raise InvalidFeedError(
            f"the ZIP file is not a static GTFS schedule; it has no {missing[0]}"
        )
    return archive


def _load(archive: zipfile.ZipFile, stop_ids: frozenset[str]) -> Schedule:
    timezone = ZoneInfo(next(_rows(archive, "agency.txt", "agency_timezone"))[0])

    # Frequency-based trips have no fixed times, only an interval.
    frequency_based = set()
    if "frequencies.txt" in archive.namelist():
        frequency_based = {
            trip_id for (trip_id,) in _rows(archive, "frequencies.txt", "trip_id")
        }

    stops: defaultdict[str, list[ScheduledStop]] = defaultdict(list)
    for stop_id, trip_id, sequence, arrival, departure in _rows(
        archive,
        "stop_times.txt",
        "stop_id",
        "trip_id",
        "stop_sequence",
        "arrival_time",
        "departure_time",
    ):
        if stop_id not in stop_ids or trip_id in frequency_based:
            continue
        # Times are optional between timepoints.
        if not (arrival or departure):
            continue
        stops[trip_id].append(
            ScheduledStop(
                stop_id=stop_id,
                sequence=int(sequence),
                arrival=_seconds(arrival or departure),
                departure=_seconds(departure or arrival),
            )
        )

    earlier = _earlier_stops(archive, stops)
    trips = {
        trip_id: ScheduledTrip(
            route_id=route_id,
            direction_id=int(direction_id) if direction_id else None,
            stops=tuple(stops[trip_id]),
            earlier=earlier[trip_id],
            service_id=service_id,
        )
        for trip_id, route_id, direction_id, service_id in _rows(
            archive, "trips.txt", "trip_id", "route_id", "direction_id", "service_id"
        )
        if trip_id in stops
    }
    directions: defaultdict[str, set[int]] = defaultdict(set)
    for trip in trips.values():
        if trip.direction_id is not None:
            for stop in trip.stops:
                directions[stop.stop_id].add(trip.direction_id)

    stations = {}
    if "stops.txt" in archive.namelist():
        stations = {
            stop_id: station
            for stop_id, station in _rows(
                archive, "stops.txt", "stop_id", "parent_station"
            )
            if station and stop_id in stop_ids
        }
    return Schedule(
        timezone=timezone,
        trips=trips,
        stations=stations,
        directions={stop_id: frozenset(ids) for stop_id, ids in directions.items()},
        services=_services(archive, {trip.service_id for trip in trips.values()}),
    )


def _services(archive: zipfile.ZipFile, wanted: set[str]) -> dict[str, Service]:
    """Read the days on which the services of the wanted trips run."""
    names = archive.namelist()
    base: dict[str, tuple[frozenset[int], date | None, date | None]] = {}
    if "calendar.txt" in names:
        columns = (
            "monday",
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
            "sunday",
        )
        for service_id, first, last, *flags in _rows(
            archive, "calendar.txt", "service_id", "start_date", "end_date", *columns
        ):
            if service_id in wanted:
                base[service_id] = (
                    frozenset(i for i, flag in enumerate(flags) if flag == "1"),
                    _date(first),
                    _date(last),
                )
    added: defaultdict[str, set[date]] = defaultdict(set)
    removed: defaultdict[str, set[date]] = defaultdict(set)
    if "calendar_dates.txt" in names:
        for service_id, day, exception in _rows(
            archive, "calendar_dates.txt", "service_id", "date", "exception_type"
        ):
            if service_id in wanted and exception in ("1", "2"):
                (added if exception == "1" else removed)[service_id].add(_date(day))
    services = {}
    for service_id in base.keys() | added.keys() | removed.keys():
        days, start, end = base.get(service_id, (frozenset(), None, None))
        services[service_id] = Service(
            weekdays=days,
            start=start,
            end=end,
            added=frozenset(added[service_id]),
            removed=frozenset(removed[service_id]),
        )
    return services


def _date(value: str) -> date:
    return datetime.strptime(value, "%Y%m%d").date()


def _earlier_stops(
    archive: zipfile.ZipFile, stops: Mapping[str, list[ScheduledStop]]
) -> dict[str, dict[int, tuple[int, int]]]:
    """Read the times of the stops before the last wanted stop of each trip."""
    last = {
        trip_id: max(stop.sequence for stop in rows) for trip_id, rows in stops.items()
    }
    earlier: dict[str, dict[int, tuple[int, int]]] = {trip_id: {} for trip_id in stops}
    for trip_id, sequence, arrival, departure in _rows(
        archive,
        "stop_times.txt",
        "trip_id",
        "stop_sequence",
        "arrival_time",
        "departure_time",
    ):
        if trip_id in last and (arrival or departure) and int(sequence) < last[trip_id]:
            earlier[trip_id][int(sequence)] = (
                _seconds(arrival or departure),
                _seconds(departure or arrival),
            )
    return earlier


def _rows(archive: zipfile.ZipFile, name: str, *columns: str) -> Iterator[list[str]]:
    """Yield the given columns of each row; a column the file lacks is empty."""
    with archive.open(name) as raw:
        reader = csv.reader(io.TextIOWrapper(raw, "utf-8-sig", newline=""))
        header = [column.strip() for column in next(reader, [])]
        indexes = [
            header.index(column) if column in header else None for column in columns
        ]
        for row in reader:
            if row:
                yield [
                    row[index].strip() if index is not None and index < len(row) else ""
                    for index in indexes
                ]


def _seconds(value: str) -> int:
    """Convert HH:MM:SS, which can be past 24:00:00, to seconds."""
    hours, minutes, seconds = value.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds)
