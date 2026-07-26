from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

from engine.data.health import DataHealthResult
from engine.persistence import RepositoryStatus


class AtlasFileFormatter(logging.Formatter):
    _DEFAULTS = {
        "market": "-",
        "sequence_id": "-",
        "trade_id": "-",
        "old_state": "-",
        "new_state": "-",
        "reason_code": "-",
    }

    def format(self, record: logging.LogRecord) -> str:
        for name, value in self._DEFAULTS.items():
            if not hasattr(record, name):
                setattr(record, name, value)
        return super().format(record)


@dataclass(frozen=True, slots=True)
class EngineHealthStatus:
    status: str
    last_successful_data_fetch: int | None
    data_age_seconds: float | None
    last_analysis: int | None
    active_setups: int
    error_count: int
    database_status: str
    api_status: str
    average_runtime_ms: float | None
    warnings: tuple[str, ...] = ()


def configure_logging(
    *,
    level: int = logging.INFO,
    log_path: str | Path = "logs/atlas.log",
) -> None:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    if any(getattr(handler, "_atlas_handler", False) for handler in root.handlers):
        return
    console_formatter = logging.Formatter("%(levelname)s | %(name)s | %(message)s")
    file_formatter = AtlasFileFormatter(
        "%(asctime)s | %(levelname)s | component=%(name)s | "
        "market=%(market)s | sequence_id=%(sequence_id)s | trade_id=%(trade_id)s | "
        "old_state=%(old_state)s | new_state=%(new_state)s | "
        "reason_code=%(reason_code)s | %(message)s"
    )
    console = logging.StreamHandler()
    console.setFormatter(console_formatter)
    # Runtime events reach the terminal through the guarded CLI queue. Keeping
    # technical background logs out of stdout prevents them from corrupting an
    # active input prompt; critical startup failures remain visible.
    console.setLevel(logging.CRITICAL)
    console._atlas_handler = True  # type: ignore[attr-defined]
    file_handler = RotatingFileHandler(
        path,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(file_formatter)
    file_handler.setLevel(level)
    file_handler._atlas_handler = True  # type: ignore[attr-defined]
    root.setLevel(level)
    root.addHandler(console)
    root.addHandler(file_handler)


class EngineHealthEngine:
    def build(
        self,
        *,
        data_health: DataHealthResult | None,
        repository_status: RepositoryStatus | None,
        last_data_fetch: int | None,
        last_analysis: int | None,
        active_setups: int,
        error_count: int,
        average_runtime_ms: float | None,
        api_status: str,
    ) -> EngineHealthStatus:
        warnings: list[str] = []
        if data_health is None:
            warnings.append("Data Health wurde noch nicht berechnet.")
        elif data_health.warnings:
            warnings.extend(data_health.warnings)
        if repository_status is not None and not repository_status.available:
            warnings.append(
                f"Datenbank nicht verfügbar: {repository_status.error or 'unbekannt'}"
            )
        database_status = (
            "disabled"
            if repository_status is None
            else "healthy" if repository_status.available else "error"
        )
        status = "healthy"
        if error_count or database_status == "error":
            status = "error"
        elif warnings:
            status = "warning"
        return EngineHealthStatus(
            status=status,
            last_successful_data_fetch=last_data_fetch,
            data_age_seconds=(
                data_health.data_age_seconds if data_health is not None else None
            ),
            last_analysis=last_analysis,
            active_setups=active_setups,
            error_count=error_count,
            database_status=database_status,
            api_status=api_status,
            average_runtime_ms=average_runtime_ms,
            warnings=tuple(dict.fromkeys(warnings)),
        )


def utc_now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)
