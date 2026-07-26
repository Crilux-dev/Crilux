from __future__ import annotations

import pytest

from engine.configuration import AtlasConfig, MarketsConfig, WatchlistsConfig
from engine.market_selection import MarketSelector


def test_single_configured_market_is_selected() -> None:
    config = AtlasConfig(
        markets=MarketsConfig(enabled=("BTC-USDT-SWAP",)),
    )

    assert MarketSelector(config).resolve().symbols == ("BTC-USDT-SWAP",)


def test_cli_markets_override_configuration_and_are_deduplicated() -> None:
    config = AtlasConfig(
        markets=MarketsConfig(enabled=("BTC-USDT-SWAP",)),
    )

    result = MarketSelector(config).resolve(
        markets=("eth-usdt-swap", "ETH-USDT-SWAP", "SOL-USDT-SWAP")
    )

    assert result.source == "cli"
    assert result.symbols == ("ETH-USDT-SWAP", "SOL-USDT-SWAP")


def test_named_watchlist_is_resolved() -> None:
    config = AtlasConfig(
        watchlists=WatchlistsConfig(
            groups={"custom": ("DOGE-USDT-SWAP", "XRP-USDT-SWAP")}
        )
    )

    result = MarketSelector(config).resolve(watchlist="custom")

    assert result.symbols == ("DOGE-USDT-SWAP", "XRP-USDT-SWAP")


def test_invalid_market_is_rejected_before_scanning() -> None:
    with pytest.raises(ValueError, match="OKX-Swap-Symbol"):
        MarketSelector(AtlasConfig()).resolve(markets=("BTC",))


def test_interactive_selection_requires_confirmation() -> None:
    answers = iter(("1,3", "ja"))
    result = MarketSelector(AtlasConfig()).interactive(
        input_fn=lambda _: next(answers),
        output_fn=lambda _: None,
    )

    assert result.symbols == ("BTC-USDT-SWAP", "SOL-USDT-SWAP")
