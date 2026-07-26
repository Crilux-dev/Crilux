import hashlib
import json
import logging
import os
import socket
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from engine.market.candle import Candle
from engine.market.market_data import MarketData

LOGGER = logging.getLogger(__name__)


class CandleLoader:
    """
    Lädt öffentliche Candlestick-Daten direkt über die OKX REST API.

    Es wird keine externe OKX-CLI und kein API-Key benötigt.
    Standardmäßig wird für europäische Nutzer die EEA-Domain verwendet.

    Die Domain kann bei Bedarf über die Umgebungsvariable
    OKX_BASE_URL geändert werden.
    """

    DEFAULT_BASE_URL = "https://eea.okx.com"
    CANDLES_ENDPOINT = "/api/v5/market/candles"

    TIMEFRAMES = (
        "4H",
        "1H",
        "15m",
        "5m",
        "1m",
    )

    def __init__(
        self,
        *,
        timeout_seconds: int = 15,
        only_closed_candles: bool = True,
        candle_limit: int = 100,
        retries: int = 3,
        retry_backoff_seconds: float = 0.5,
        cache_enabled: bool = True,
        cache_dir: str | Path = "data/cache",
        cache_max_age_seconds: int = 900,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds muss größer als 0 sein.")
        if not 1 <= retries <= 10:
            raise ValueError("retries muss zwischen 1 und 10 liegen.")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds darf nicht negativ sein.")
        if not 1 <= candle_limit <= 299:
            raise ValueError("candle_limit muss zwischen 1 und 299 liegen.")
        if cache_max_age_seconds < 0:
            raise ValueError("cache_max_age_seconds darf nicht negativ sein.")

        self.base_url = os.getenv(
            "OKX_BASE_URL",
            self.DEFAULT_BASE_URL,
        ).rstrip("/")

        self.timeout_seconds = timeout_seconds
        self.only_closed_candles = only_closed_candles
        self.candle_limit = candle_limit
        self.retries = retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.cache_enabled = cache_enabled
        self.cache_dir = Path(cache_dir)
        self.cache_max_age_seconds = cache_max_age_seconds
        self.server_time_offset_ms = 0
        self.server_time_synchronized = False
        self.last_server_time_sync_ms: int | None = None
        self.warnings: list[str] = []

    def _load_timeframe(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 100,
    ) -> list[Candle]:
        """
        Lädt einen Timeframe von OKX.

        OKX liefert die neuesten Kerzen zuerst.
        Atlas benötigt sie jedoch chronologisch:
        älteste Kerze zuerst, neueste Kerze zuletzt.
        """

        if not symbol.strip():
            raise ValueError("Das Symbol darf nicht leer sein.")

        if timeframe not in self.TIMEFRAMES:
            raise ValueError(f"Nicht unterstützter Timeframe: {timeframe}")

        if limit <= 0:
            raise ValueError("Das Candle-Limit muss größer als 0 sein.")

        if limit > 299 and self.only_closed_candles:
            raise ValueError(
                "Bei only_closed_candles=True sind maximal "
                "299 Kerzen pro Anfrage möglich."
            )

        if limit > 300:
            raise ValueError("OKX erlaubt maximal 300 Kerzen pro Anfrage.")

        # Eine zusätzliche Kerze laden, weil die aktuell laufende
        # Kerze von OKX den Status confirm=0 besitzen kann.
        request_limit = limit

        if self.only_closed_candles:
            request_limit = min(limit + 1, 300)

        params = {
            "instId": symbol.strip().upper(),
            "bar": timeframe,
            "limit": str(request_limit),
        }

        url = f"{self.base_url}" f"{self.CANDLES_ENDPOINT}" f"?{urlencode(params)}"

        payload = self._request_json(url)

        api_code = str(payload.get("code", ""))

        if api_code != "0":
            api_message = payload.get(
                "msg",
                "Unbekannter OKX-API-Fehler.",
            )

            raise RuntimeError(f"OKX API Fehler {api_code}: {api_message}")

        raw_candles = payload.get("data")

        if not isinstance(raw_candles, list):
            raise RuntimeError("OKX hat keine gültige Candle-Liste geliefert.")

        candles: list[Candle] = []

        for raw_candle in raw_candles:
            candle = self._parse_candle(raw_candle)

            if self.only_closed_candles and not candle.is_closed:
                continue

            candles.append(candle)

        # OKX liefert normalerweise neueste -> älteste Kerze.
        # Atlas arbeitet mit älteste -> neueste Kerze.
        candles.sort(key=lambda candle: candle.timestamp)

        if len(candles) < limit:
            raise RuntimeError(
                f"OKX lieferte für {timeframe} nur "
                f"{len(candles)} abgeschlossene Kerzen, "
                f"benötigt wurden {limit}."
            )

        return candles[-limit:]

    def load_timeframe(
        self,
        symbol: str,
        timeframe: str,
        *,
        limit: int | None = None,
    ) -> list[Candle]:
        """Load one timeframe for incremental scanner updates.

        The method deliberately reuses the exact validation, retry, cache and
        closed-candle rules of the initial market load.
        """

        return self._load_timeframe(
            symbol=symbol,
            timeframe=timeframe,
            limit=limit if limit is not None else self.candle_limit,
        )

    def load_since(
        self,
        symbol: str,
        timeframe: str,
        *,
        since_timestamp: int,
        max_bars: int = 1_440,
    ) -> list[Candle]:
        """Backfill closed recent candles newer than ``since_timestamp``.

        OKX exposes at most 300 rows per page and up to 1,440 recent rows on
        the candles endpoint. Pages are walked backwards until the persisted
        timestamp is bridged; an incomplete bridge fails closed.
        """

        if timeframe not in self.TIMEFRAMES:
            raise ValueError(f"Nicht unterstützter Timeframe: {timeframe}")
        if since_timestamp <= 0 or not 1 <= max_bars <= 1_440:
            raise ValueError("Backfill-Zeitstempel oder -Grenze ist ungültig.")
        pages = (max_bars + 299) // 300
        cursor: int | None = None
        collected: dict[int, Candle] = {}
        bridge_reached = False
        for _ in range(pages):
            params = {
                "instId": symbol.strip().upper(),
                "bar": timeframe,
                "limit": "300",
            }
            if cursor is not None:
                params["after"] = str(cursor)
            url = f"{self.base_url}{self.CANDLES_ENDPOINT}?{urlencode(params)}"
            payload = self._request_json(url)
            if str(payload.get("code", "")) != "0":
                raise RuntimeError(
                    f"OKX API Fehler {payload.get('code')}: "
                    f"{payload.get('msg', 'unbekannt')}"
                )
            raw_candles = payload.get("data")
            if not isinstance(raw_candles, list) or not raw_candles:
                break
            page = tuple(self._parse_candle(item) for item in raw_candles)
            for candle in page:
                if candle.is_closed:
                    collected[int(candle.timestamp)] = candle
            earliest = min(int(candle.timestamp) for candle in page)
            if earliest <= since_timestamp:
                bridge_reached = True
                break
            if cursor == earliest:
                break
            cursor = earliest
        newer = sorted(
            (
                candle
                for timestamp, candle in collected.items()
                if timestamp > since_timestamp
            ),
            key=lambda item: item.timestamp,
        )
        if not bridge_reached and newer:
            raise RuntimeError(
                f"{timeframe}: Backfill konnte den gespeicherten Zeitstempel "
                "innerhalb des sicheren 1.440-Kerzen-Fensters nicht erreichen."
            )
        return newer

    def load(
        self,
        symbol: str,
    ) -> MarketData:
        """
        Lädt alle für Atlas benötigten Timeframes.
        """

        market = MarketData()
        self.warnings.clear()
        self.synchronize_server_time()

        for timeframe in self.TIMEFRAMES:
            LOGGER.info("Lade %s für %s", timeframe, symbol)

            candles = self._load_timeframe(
                symbol=symbol,
                timeframe=timeframe,
                limit=self.candle_limit,
            )

            market.add_timeframe(
                timeframe,
                candles,
            )

            LOGGER.info("%s: %s abgeschlossene Kerzen geladen", timeframe, len(candles))

        return market

    def _request_json(
        self,
        url: str,
        *,
        allow_cache: bool = True,
    ) -> dict:
        request = Request(
            url=url,
            method="GET",
            headers={
                "Accept": "application/json",
                "User-Agent": "Atlas-Trading-Engine/2.0",
            },
        )
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                with urlopen(request, timeout=self.timeout_seconds) as response:
                    response_text = response.read().decode("utf-8")
                payload = json.loads(response_text)
                if not isinstance(payload, dict):
                    raise TypeError("Die OKX-Antwort besitzt kein Objektformat.")
                if allow_cache:
                    self._write_cache(url, payload)
                return payload
            except HTTPError as error:
                last_error = error
                retryable = error.code == 429 or 500 <= error.code < 600
                if not retryable or attempt == self.retries:
                    break
            except (
                URLError,
                TimeoutError,
                socket.timeout,
                json.JSONDecodeError,
            ) as error:
                last_error = error
                if attempt == self.retries:
                    break
            if self.retry_backoff_seconds:
                time.sleep(self.retry_backoff_seconds * (2 ** (attempt - 1)))

        if allow_cache:
            cached = self._read_cache(url)
            if cached is not None:
                self.warnings.append(
                    "OKX war nicht erreichbar; Atlas verwendet den letzten "
                    "zulässigen lokalen Candle-Cache."
                )
                return cached
        if isinstance(last_error, HTTPError):
            raise RuntimeError(
                f"OKX HTTP-Fehler {last_error.code}: {last_error.reason}."
            ) from last_error
        if isinstance(last_error, (TimeoutError, socket.timeout)):
            raise RuntimeError(
                f"OKX-Timeout nach {self.timeout_seconds} Sekunden und "
                f"{self.retries} Versuchen."
            ) from last_error
        raise RuntimeError(
            f"OKX konnte nach {self.retries} Versuchen nicht erreicht werden: "
            f"{last_error!s}"
        ) from last_error

    def synchronize_server_time(self) -> bool:
        url = f"{self.base_url}/api/v5/public/time"
        try:
            payload = self._request_json(url, allow_cache=False)
            data = payload.get("data", [])
            server_timestamp = int(data[0]["ts"])
            self.server_time_offset_ms = server_timestamp - int(time.time() * 1000)
            self.server_time_synchronized = True
            self.last_server_time_sync_ms = int(time.time() * 1000)
            if abs(self.server_time_offset_ms) > 5_000:
                self.warnings.append(
                    "Lokale Uhr und OKX-Serverzeit weichen um mehr als fünf "
                    "Sekunden voneinander ab."
                )
        except (KeyError, IndexError, TypeError, ValueError, RuntimeError) as error:
            self.server_time_offset_ms = 0
            self.server_time_synchronized = False
            self.last_server_time_sync_ms = None
            self.warnings.append(
                f"OKX-Serverzeit konnte nicht synchronisiert werden: {error}"
            )
        return self.server_time_synchronized

    def _synchronize_server_time(self) -> None:
        """Kompatibilitätsadapter für ältere interne Aufrufer."""

        self.synchronize_server_time()

    def _cache_path(self, url: str) -> Path:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _write_cache(self, url: str, payload: dict) -> None:
        if not self.cache_enabled:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_record = {
            "cached_at": int(time.time()),
            "payload": payload,
        }
        self._cache_path(url).write_text(
            json.dumps(cache_record, separators=(",", ":")),
            encoding="utf-8",
        )

    def _read_cache(self, url: str) -> dict | None:
        if not self.cache_enabled:
            return None
        path = self._cache_path(url)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            age = int(time.time()) - int(record["cached_at"])
            payload = record["payload"]
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return None
        if age > self.cache_max_age_seconds or not isinstance(payload, dict):
            return None
        return payload

    @staticmethod
    def _parse_candle(
        raw_candle,
    ) -> Candle:
        """
        OKX Candle-Format:

        [
            timestamp,
            open,
            high,
            low,
            close,
            volume,
            volume_currency,
            volume_quote_currency,
            confirm
        ]
        """

        if not isinstance(
            raw_candle,
            (list, tuple),
        ):
            raise RuntimeError(
                "OKX lieferte eine Candle " "in einem ungültigen Format."
            )

        if len(raw_candle) < 6:
            raise RuntimeError("Die OKX-Candle enthält zu wenige Werte.")

        try:
            timestamp = int(raw_candle[0])
            open_price = float(raw_candle[1])
            high_price = float(raw_candle[2])
            low_price = float(raw_candle[3])
            close_price = float(raw_candle[4])
            volume = float(raw_candle[5])

            is_closed = str(raw_candle[8]) == "1" if len(raw_candle) > 8 else True

        except (TypeError, ValueError, IndexError) as error:
            raise RuntimeError(
                "Eine OKX-Candle konnte nicht " "in Zahlen umgewandelt werden."
            ) from error

        return Candle(
            timestamp=timestamp,
            open=open_price,
            high=high_price,
            low=low_price,
            close=close_price,
            volume=volume,
            is_closed=is_closed,
        )
