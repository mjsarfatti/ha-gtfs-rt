"""Coordinator that polls one GTFS-realtime feed."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging

from google.transit import gtfs_realtime_pb2

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed
from homeassistant.util import dt as dt_util

from .alerts import Alert, build_alerts
from .const import (
    CONF_HEADERS,
    CONF_INCLUDE_SCHEDULED,
    CONF_SERVICE_ALERT_URL,
    CONF_STATIC_GTFS_URL,
    CONF_STOP_ID,
    CONF_TRIP_UPDATE_URL,
    CONF_VEHICLE_POSITION_URL,
    DEFAULT_SCAN_INTERVAL,
    DOMAIN,
    LIVE_TIME_TO_LIVE,
    SCHEDULE_REFRESH_INTERVAL,
    SCHEDULE_RETRY_INTERVAL,
    SCHEDULED_HORIZON,
    SUBENTRY_TYPE_DEPARTURE,
)
from .feed import (
    Departure,
    FeedAuthError,
    FeedError,
    TripState,
    async_fetch,
    build_departures,
    parse_feed,
    to_datetime,
    trip_states,
)
from .schedule import Schedule, async_download, load_schedule, schedule_headers
from .timetable import ScheduledDepartures

_LOGGER = logging.getLogger(__name__)

VEHICLE_POSITIONS = "Vehicle positions"
SERVICE_ALERTS = "Service alerts"

type GtfsRtConfigEntry = ConfigEntry[GtfsRtCoordinator]


@dataclass(frozen=True, slots=True)
class GtfsRtData:
    """Upcoming departures and active alerts from the latest successful poll."""

    departures: dict[str, list[Departure]]
    feed_timestamp: datetime | None
    # None if there is no alerts feed, or it couldn't be loaded.
    alerts: list[Alert] | None = None
    # False while the trip updates feed is down; only scheduled departures are
    # then up to date.
    live_feed: bool = True


class GtfsRtCoordinator(DataUpdateCoordinator[GtfsRtData]):
    """Fetch a trip updates feed (and optional vehicle positions feed)."""

    config_entry: GtfsRtConfigEntry | None

    def __init__(
        self,
        hass: HomeAssistant,
        config_entry: GtfsRtConfigEntry | None,
        *,
        trip_update_url: str,
        vehicle_position_url: str | None = None,
        service_alert_url: str | None = None,
        static_gtfs_url: str | None = None,
        stop_ids: Collection[str] = (),
        scheduled_stop_ids: Collection[str] = (),
        headers: Mapping[str, str] | None = None,
        update_interval: timedelta = DEFAULT_SCAN_INTERVAL,
    ) -> None:
        """Initialize the coordinator."""
        super().__init__(
            hass,
            _LOGGER,
            config_entry=config_entry,
            name=config_entry.title if config_entry else DOMAIN,
            update_interval=update_interval,
        )
        self.trip_update_url = trip_update_url
        self.vehicle_position_url = vehicle_position_url
        self.service_alert_url = service_alert_url
        self.static_gtfs_url = static_gtfs_url
        self._stop_ids = frozenset(stop_ids)
        # The stops with a sensor that lists scheduled departures.
        self._scheduled_stop_ids = frozenset(scheduled_stop_ids)
        self._scheduled = ScheduledDepartures()
        self._live_since: datetime | None = None
        self._headers = dict(headers or {})
        self._session = async_get_clientsession(hass)
        # Problems with the feeds that only enrich departures, by feed name.
        self.optional_feed_errors: dict[str, str] = {}
        self.schedule: Schedule | None = None
        self.schedule_error: str | None = None
        self._schedule_due = dt_util.utcnow()
        # YAML setups keep running when the first poll fails; start empty, not None.
        self.data = GtfsRtData(departures={}, feed_timestamp=None)

    @classmethod
    def from_config_entry(
        cls, hass: HomeAssistant, entry: GtfsRtConfigEntry
    ) -> GtfsRtCoordinator:
        """Create a coordinator for a config entry."""
        return cls(
            hass,
            entry,
            trip_update_url=entry.data[CONF_TRIP_UPDATE_URL],
            vehicle_position_url=entry.data.get(CONF_VEHICLE_POSITION_URL),
            service_alert_url=entry.data.get(CONF_SERVICE_ALERT_URL),
            static_gtfs_url=entry.data.get(CONF_STATIC_GTFS_URL),
            stop_ids=[
                subentry.data[CONF_STOP_ID]
                for subentry in entry.subentries.values()
                if subentry.subentry_type == SUBENTRY_TYPE_DEPARTURE
            ],
            scheduled_stop_ids=[
                subentry.data[CONF_STOP_ID]
                for subentry in entry.subentries.values()
                if subentry.subentry_type == SUBENTRY_TYPE_DEPARTURE
                and subentry.data.get(CONF_INCLUDE_SCHEDULED)
            ],
            headers=entry.data.get(CONF_HEADERS),
        )

    async def _async_update_data(self) -> GtfsRtData:
        """Fetch the feeds and index upcoming departures."""
        trip_feed: gtfs_realtime_pb2.FeedMessage | None
        try:
            trip_feed = await self._async_load(self.trip_update_url)
        except FeedError as err:
            # Sensors that list scheduled departures keep working from the schedule.
            if not (self._scheduled_stop_ids and self.schedule):
                if isinstance(err, FeedAuthError):
                    raise UpdateFailed(
                        f"Trip updates feed rejected the credentials ({err})"
                    ) from err
                raise UpdateFailed(f"Error loading trip updates feed: {err}") from err
            _LOGGER.warning(
                "Trip updates feed unavailable, using the schedule: %s", err
            )
            trip_feed = None

        vehicle_feed = await self._async_load_optional(
            VEHICLE_POSITIONS, self.vehicle_position_url
        )
        alert_feed = await self._async_load_optional(
            SERVICE_ALERTS, self.service_alert_url
        )

        self._async_refresh_schedule_if_due()
        now = dt_util.utcnow()
        departures = await self.hass.async_add_executor_job(
            self._build_departures, trip_feed, vehicle_feed, now
        )
        alerts = None
        if alert_feed is not None:
            alerts = build_alerts(
                alert_feed, dt_util.utcnow(), self.hass.config.language
            )
        feed_timestamp = None
        if trip_feed is None:
            feed_timestamp = self.data.feed_timestamp
        else:
            self._live_since = now
            if trip_feed.header.HasField("timestamp"):
                feed_timestamp = to_datetime(trip_feed.header.timestamp)
        return GtfsRtData(
            departures=departures,
            feed_timestamp=feed_timestamp,
            alerts=alerts,
            live_feed=trip_feed is not None,
        )

    def _build_departures(
        self,
        trip_feed: gtfs_realtime_pb2.FeedMessage | None,
        vehicle_feed: gtfs_realtime_pb2.FeedMessage | None,
        now: datetime,
    ) -> dict[str, list[Departure]]:
        """Return the live departures, with scheduled ones added where wanted."""
        schedule = self.schedule
        if trip_feed is None:
            # Live times go stale quickly: a vehicle that was due soon has passed.
            fresh = self._live_since and now - self._live_since <= LIVE_TIME_TO_LIVE
            live = {
                stop_id: [
                    departure
                    for departure in departures
                    if departure.realtime and departure.time > now
                ]
                for stop_id, departures in self.data.departures.items()
                if fresh
            }
            states: dict[str, TripState] = {}
        else:
            live = build_departures(trip_feed, vehicle_feed, now, schedule)
            states = trip_states(trip_feed)
            if schedule and self._scheduled_stop_ids:
                self._scheduled.observe(live, self._scheduled_stop_ids, now)
        if not (schedule and self._scheduled_stop_ids):
            return live
        return self._scheduled.merge(
            live, states, schedule, self._scheduled_stop_ids, now, SCHEDULED_HORIZON
        )

    async def _async_load_optional(
        self, name: str, url: str | None
    ) -> gtfs_realtime_pb2.FeedMessage | None:
        """Load a feed that only enriches departures; never fail the update over it."""
        if not url:
            return None
        try:
            feed = await self._async_load(url)
        except FeedError as err:
            if name not in self.optional_feed_errors:
                _LOGGER.warning(
                    "%s feed unavailable, continuing without it: %s", name, err
                )
            self.optional_feed_errors[name] = str(err)
            return None
        if self.optional_feed_errors.pop(name, None) is not None:
            _LOGGER.info("%s feed is available again", name)
        return feed

    @callback
    def _async_refresh_schedule_if_due(self) -> None:
        """Load the static schedule in the background; it can take a minute."""
        now = dt_util.utcnow()
        if not self.static_gtfs_url or not self._stop_ids or now < self._schedule_due:
            return
        # Also keeps polls from starting a second download during this one.
        self._schedule_due = now + SCHEDULE_RETRY_INTERVAL
        load = self._async_load_schedule(self.static_gtfs_url)
        name = f"{DOMAIN} static schedule"
        if self.config_entry:
            self.config_entry.async_create_background_task(self.hass, load, name)
        else:
            self.hass.async_create_background_task(load, name)

    async def _async_load_schedule(self, url: str) -> None:
        headers = schedule_headers(url, self.trip_update_url, self._headers)
        try:
            file = await async_download(self._session, url, headers)
            schedule = await self.hass.async_add_executor_job(
                load_schedule, file, self._stop_ids
            )
        except FeedError as err:
            if self.schedule_error is None:
                _LOGGER.warning("Static GTFS schedule unavailable: %s", err)
            self.schedule_error = str(err)
            return
        if self.schedule_error is not None:
            _LOGGER.info("Static GTFS schedule is available again")
        self.schedule_error = None
        self._schedule_due = dt_util.utcnow() + SCHEDULE_REFRESH_INTERVAL
        first_load = self.schedule is None
        self.schedule = schedule
        if first_load:
            # Sensors may have been waiting for it.
            await self.async_refresh()

    async def _async_load(self, url: str) -> gtfs_realtime_pb2.FeedMessage:
        content = await async_fetch(self._session, url, self._headers)
        # Large feeds take a while to decode; keep that off the event loop.
        return await self.hass.async_add_executor_job(parse_feed, content)
