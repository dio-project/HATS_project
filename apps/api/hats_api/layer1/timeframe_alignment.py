"""DST-aware FX bar alignment anchored to the New York 17:00 close."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from math import ceil
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from hats_api.layer1.quote_aggregation import BarInterval


class ForexCalendarError(ValueError):
    """Raised when a requested FX bar interval is not calendar-aligned."""


_TIMEFRAME_HOURS = {"1h": 1, "4h": 4, "1d": 24}


def _utc(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ForexCalendarError(f"{field_name} must be timezone-aware")
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class ForexSessionCalendar:
    """FX weekly session calendar using the conventional New York close.

    A trading session opens Sunday through Thursday at 17:00 America/New_York
    and closes at 17:00 on the next local calendar day. Friday 17:00 through
    Sunday 17:00 is closed. The 4H and 1D bars are anchored to this close;
    1H boundaries coincide with UTC hour boundaries because New York's UTC
    offset is a whole number of hours.
    """

    timezone_name: str = "America/New_York"
    daily_close_hour: int = 17
    excluded_session_open_dates: frozenset[date] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.daily_close_hour != 17:
            raise ForexCalendarError("v1 FX calendar is fixed to the New York 17:00 close")
        try:
            ZoneInfo(self.timezone_name)
        except (ZoneInfoNotFoundError, TypeError) as exc:
            raise ForexCalendarError("timezone_name must be a valid IANA timezone") from exc
        if not isinstance(self.excluded_session_open_dates, frozenset):
            raise ForexCalendarError("excluded_session_open_dates must be a frozenset")

    def _anchor_utc(self, session_date: date) -> datetime:
        zone = ZoneInfo(self.timezone_name)
        local_anchor = datetime.combine(session_date, time(self.daily_close_hour), tzinfo=zone)
        return local_anchor.astimezone(UTC)

    def expected_intervals(
        self,
        start_time_utc: datetime,
        end_time_utc: datetime,
        *,
        timeframe: str,
    ) -> tuple[BarInterval, ...]:
        """Return complete expected intervals inside [start, end), excluding weekends."""
        start = _utc(start_time_utc, "start_time_utc")
        end = _utc(end_time_utc, "end_time_utc")
        normalized_timeframe = timeframe.strip().lower() if isinstance(timeframe, str) else ""
        if normalized_timeframe not in _TIMEFRAME_HOURS:
            raise ForexCalendarError("timeframe must be one of 1h, 4h, or 1d")
        if end <= start:
            raise ForexCalendarError("end_time_utc must follow start_time_utc")
        zone = ZoneInfo(self.timezone_name)
        first_date = start.astimezone(zone).date() - timedelta(days=2)
        last_date = end.astimezone(zone).date() + timedelta(days=1)
        duration = timedelta(hours=_TIMEFRAME_HOURS[normalized_timeframe])
        intervals: list[BarInterval] = []
        session_date = first_date
        while session_date <= last_date:
            if session_date.weekday() in (6, 0, 1, 2, 3) and session_date not in self.excluded_session_open_dates:
                session_open = self._anchor_utc(session_date)
                session_close = self._anchor_utc(session_date + timedelta(days=1))
                session_seconds = (session_close - session_open).total_seconds()
                duration_seconds = duration.total_seconds()
                if session_seconds % duration_seconds:
                    raise ForexCalendarError("session duration is not divisible by requested timeframe")
                interval_count = int(session_seconds // duration_seconds)
                for index in range(interval_count):
                    opened = session_open + duration * index
                    closed = opened + duration
                    if opened >= start and closed <= end:
                        intervals.append(BarInterval(opened, closed))
            session_date += timedelta(days=1)
        return tuple(intervals)

    def history_intervals(
        self,
        *,
        end_time_utc: datetime,
        timeframe: str,
        count: int,
    ) -> tuple[BarInterval, ...]:
        """Return the last count completed intervals ending exactly at end_time_utc."""
        end = _utc(end_time_utc, "end_time_utc")
        normalized_timeframe = timeframe.strip().lower() if isinstance(timeframe, str) else ""
        if normalized_timeframe not in _TIMEFRAME_HOURS:
            raise ForexCalendarError("timeframe must be one of 1h, 4h, or 1d")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ForexCalendarError("count must be a positive integer")
        trading_days = count * _TIMEFRAME_HOURS[normalized_timeframe] / 24
        lookback_days = max(14, ceil(trading_days * 1.6) + 14)
        intervals = self.expected_intervals(
            end - timedelta(days=lookback_days),
            end,
            timeframe=normalized_timeframe,
        )
        if len(intervals) < count:
            raise ForexCalendarError("insufficient calendar intervals for requested history")
        selected = intervals[-count:]
        if selected[-1].close_time_utc != end:
            raise ForexCalendarError("requested end time is not a completed FX session boundary")
        return selected
