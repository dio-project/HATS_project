from datetime import UTC, datetime, timedelta

from hats_api.layer1.timeframe_alignment import ForexSessionCalendar


def test_new_york_close_alignment_produces_1d_4h_and_1h_bars():
    calendar = ForexSessionCalendar()
    daily_close = datetime(2026, 11, 26, 22, 0, tzinfo=UTC)

    daily = calendar.history_intervals(
        end_time_utc=daily_close, timeframe="1d", count=1,
    )
    four_hour = calendar.history_intervals(
        end_time_utc=daily_close, timeframe="4h", count=6,
    )
    one_hour = calendar.history_intervals(
        end_time_utc=daily_close, timeframe="1h", count=1,
    )

    assert daily[0].open_time_utc == daily_close - timedelta(hours=24)
    assert daily[0].close_time_utc == daily_close
    assert len(four_hour) == 6
    assert all(item.close_time_utc - item.open_time_utc == timedelta(hours=4) for item in four_hour)
    assert one_hour[0].open_time_utc == daily_close - timedelta(hours=1)


def test_new_york_session_calendar_handles_spring_dst_and_weekend_closure():
    calendar = ForexSessionCalendar()
    friday_close = datetime(2026, 3, 6, 22, 0, tzinfo=UTC)
    monday_close = datetime(2026, 3, 9, 21, 0, tzinfo=UTC)

    intervals = calendar.expected_intervals(
        friday_close, monday_close, timeframe="1d",
    )
    assert len(intervals) == 1
    assert intervals[0].open_time_utc == datetime(2026, 3, 8, 21, 0, tzinfo=UTC)
    assert intervals[0].close_time_utc == monday_close
    assert intervals[0].close_time_utc - intervals[0].open_time_utc == timedelta(hours=24)


def test_new_york_session_calendar_excludes_weekend_and_respects_excluded_open_dates():
    calendar = ForexSessionCalendar()
    friday_close = datetime(2026, 1, 9, 22, 0, tzinfo=UTC)
    sunday_open = datetime(2026, 1, 11, 22, 0, tzinfo=UTC)
    assert calendar.expected_intervals(
        friday_close, sunday_open, timeframe="1h",
    ) == ()

    holiday_calendar = ForexSessionCalendar(
        excluded_session_open_dates=frozenset({datetime(2026, 1, 11, tzinfo=UTC).date()}),
    )
    assert holiday_calendar.expected_intervals(
        sunday_open, sunday_open + timedelta(days=1), timeframe="1d",
    ) == ()
