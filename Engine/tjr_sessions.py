from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

from engine.configuration import SessionsConfig
from engine.timezones import resolve_timezone
from engine.tjr_models import SessionName, SessionState


@dataclass(frozen=True, slots=True)
class SessionBounds:
    session: SessionName
    start: datetime
    end: datetime

    def contains(self, moment: datetime) -> bool:
        return self.start <= moment < self.end


class TjrSessionEngine:
    """DST-safe session clock based solely on America/New_York local time."""

    def __init__(self, config: SessionsConfig) -> None:
        self.config = config
        self.timezone = resolve_timezone(config.timezone)
        self.windows = {
            SessionName.ASIA: self._parse_window(config.asia),
            SessionName.LONDON: self._parse_window(config.london),
            SessionName.NEW_YORK: self._parse_window(config.new_york),
        }

    def state(self, timestamp_ms: int) -> SessionState:
        utc_moment = datetime.fromtimestamp(timestamp_ms / 1000, timezone.utc)
        ny_moment = utc_moment.astimezone(self.timezone)
        local_moment = utc_moment.astimezone()
        anchor = self.anchor_date(ny_moment)
        session = self.session_at(ny_moment)
        tradable = (session == SessionName.LONDON and self.config.trade_london) or (
            session == SessionName.NEW_YORK and self.config.trade_new_york
        )
        reason = (
            f"{session.value.replace('_', ' ').title()}-Session ist handelbar."
            if tradable
            else "Außerhalb der handelbaren London-/New-York-Session."
        )
        return SessionState(
            session=session,
            is_tradable=tradable,
            new_york_time=ny_moment.strftime("%Y-%m-%d %H:%M:%S %Z"),
            local_time=local_moment.strftime("%Y-%m-%d %H:%M:%S %Z"),
            timestamp=timestamp_ms,
            anchor_date=anchor.isoformat(),
            reason=reason,
        )

    def session_at(self, ny_moment: datetime) -> SessionName:
        anchor = self.anchor_date(ny_moment)
        for session in (
            SessionName.ASIA,
            SessionName.LONDON,
            SessionName.NEW_YORK,
        ):
            if self.bounds(session, anchor).contains(ny_moment):
                return session
        return SessionName.CLOSED

    def anchor_date(self, ny_moment: datetime) -> date:
        asia_start, _ = self.windows[SessionName.ASIA]
        if ny_moment.timetz().replace(tzinfo=None) >= asia_start:
            return ny_moment.date() + timedelta(days=1)
        return ny_moment.date()

    def bounds(self, session: SessionName, anchor: date) -> SessionBounds:
        if session == SessionName.CLOSED:
            raise ValueError("CLOSED besitzt kein Session-Fenster.")
        start_value, end_value = self.windows[session]
        start_date = anchor
        end_date = anchor
        if session == SessionName.ASIA:
            start_date = anchor - timedelta(days=1)
        elif end_value <= start_value:
            end_date = anchor + timedelta(days=1)
        start = datetime.combine(start_date, start_value, self.timezone)
        end = datetime.combine(end_date, end_value, self.timezone)
        return SessionBounds(session, start, end)

    @staticmethod
    def timestamp_ms(moment: datetime) -> int:
        return int(moment.astimezone(timezone.utc).timestamp() * 1000)

    @staticmethod
    def _parse_window(value: str) -> tuple[time, time]:
        start, end = value.split("-")
        return TjrSessionEngine._parse_time(start), TjrSessionEngine._parse_time(end)

    @staticmethod
    def _parse_time(value: str) -> time:
        hour, minute = (int(item) for item in value.split(":"))
        return time(hour=hour, minute=minute)
