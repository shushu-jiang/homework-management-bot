from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

BEIJING_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")
ROLLOVER_WEEKDAY = 6
ROLLOVER_TIME = time(hour=22, minute=0)


def beijing_now() -> datetime:
    return datetime.now(BEIJING_TZ)


def to_beijing(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=BEIJING_TZ)
    return moment.astimezone(BEIJING_TZ)


def previous_school_week_for_day(day: date | None = None) -> tuple[int, int]:
    day = day or beijing_now().date()
    previous_day = day - timedelta(days=7)
    iso_year, iso_week, _ = previous_day.isocalendar()
    return iso_year, iso_week


def school_week_anchor(moment: datetime | None = None) -> date:
    moment = to_beijing(moment or beijing_now())
    anchor = moment.date()
    if moment.weekday() == ROLLOVER_WEEKDAY and moment.time() >= ROLLOVER_TIME:
        anchor = anchor + timedelta(days=1)
    return anchor


def current_school_week_at(moment: datetime | None = None) -> tuple[int, int]:
    anchor = school_week_anchor(moment)
    iso_year, iso_week, _ = anchor.isocalendar()
    return iso_year, iso_week


def previous_school_week(moment: datetime | None = None) -> tuple[int, int]:
    anchor = school_week_anchor(moment) - timedelta(days=7)
    iso_year, iso_week, _ = anchor.isocalendar()
    return iso_year, iso_week
