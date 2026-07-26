from __future__ import annotations

from datetime import datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

ZERO = timedelta(0)
HOUR = timedelta(hours=1)


def _first_sunday_on_or_after(value: datetime) -> datetime:
    return value + timedelta(days=(6 - value.weekday()) % 7)


def _us_dst_range(year: int) -> tuple[datetime, datetime]:
    """US rules valid since 2007: second March Sunday to first November Sunday."""

    start = _first_sunday_on_or_after(datetime(year, 3, 8, 2))
    end = _first_sunday_on_or_after(datetime(year, 11, 1, 2))
    return start, end


class _UsEasternTimezone(tzinfo):
    """Small stdlib-only fallback for Windows runtimes without ``tzdata``."""

    _standard_offset = timedelta(hours=-5)

    def tzname(self, moment: datetime | None) -> str:
        return "EDT" if self.dst(moment) else "EST"

    def utcoffset(self, moment: datetime | None) -> timedelta:
        return self._standard_offset + self.dst(moment)

    def dst(self, moment: datetime | None) -> timedelta:
        if moment is None or moment.tzinfo is None:
            return ZERO
        start, end = _us_dst_range(moment.year)
        local = moment.replace(tzinfo=None)
        if start + HOUR <= local < end - HOUR:
            return HOUR
        if end - HOUR <= local < end:
            return ZERO if moment.fold else HOUR
        if start <= local < start + HOUR:
            return HOUR if moment.fold else ZERO
        return ZERO

    def fromutc(self, moment: datetime) -> datetime:
        if moment.tzinfo is not self:
            raise ValueError("fromutc benötigt dieselbe tzinfo-Instanz.")
        start, end = _us_dst_range(moment.year)
        start = start.replace(tzinfo=self)
        end = end.replace(tzinfo=self)
        standard = moment + self._standard_offset
        daylight = standard + HOUR
        if end <= daylight < end + HOUR:
            return standard.replace(fold=1)
        if standard < start or daylight >= end:
            return standard
        if start <= standard < end - HOUR:
            return daylight
        return standard


US_EASTERN_FALLBACK = _UsEasternTimezone()


def resolve_timezone(name: str) -> tzinfo:
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        if name in {"UTC", "Etc/UTC"}:
            return timezone.utc
        if name == "America/New_York":
            return US_EASTERN_FALLBACK
        raise ValueError(f"Unbekannte Zeitzone: {name}") from None
