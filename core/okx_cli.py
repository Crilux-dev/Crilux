from __future__ import annotations

import os
import shutil
import subprocess


class OkxCliClient:
    def __init__(self) -> None:
        self.okx_command = self._find_okx_command()

    def _find_okx_command(self) -> str:
        possible_commands = ["okx.cmd", "okx.exe", "okx"]

        for command in possible_commands:
            path = shutil.which(command)
            if path:
                return path

        npm_path = os.path.expandvars(r"%APPDATA%\npm\okx.cmd")

        if os.path.isfile(npm_path):
            return npm_path

        raise FileNotFoundError(
            "OKX CLI wurde nicht gefunden. "
            "Prüfe in PowerShell den Befehl: where.exe okx"
        )

    def _run(self, args: list[str]) -> str:
        result = subprocess.run(
            [self.okx_command, *args],
            capture_output=True,
            text=True,
            check=False,
            shell=False,
        )

        if result.returncode != 0:
            error_message = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(f"OKX-Befehl fehlgeschlagen: {error_message}")

        return result.stdout.strip()

    def account_balance(self) -> str:
        return self._run(["account", "balance"])

    def ticker(self, symbol: str) -> str:
        return self._run(["market", "ticker", symbol])

    def candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 100,
    ) -> str:
        return self._run(
            [
                "market",
                "candles",
                symbol,
                "--bar",
                timeframe,
                "--limit",
                str(limit),
                "--json",
            ]
        )
