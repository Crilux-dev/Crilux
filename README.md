# KSK Multi-Strategy Agent – Starter

Diese Version ist absichtlich nur ein sicherer Grundbau.

## Ziele

- Strategien austauschbar machen
- OKX-Demo-Verbindung testen
- Keine Orders ausführen
- KSK später modular ergänzen
- ICT oder eigene Strategien später hinzufügen

## Start

Öffne PowerShell:

```powershell
cd C:\KSK-Agent
python main.py
```

Falls `python` nicht erkannt wird:

```powershell
py main.py
```

## Strategie wechseln

In `config.json`:

```json
"strategy": "ksk"
```

oder:

```json
"strategy": "ict"
```

## Sicherheitsstatus

`demo_only` muss `true` bleiben.

`execute_orders` bleibt in Version 0.1 auf `false`.

## Nächster Entwicklungsschritt

1. Exakte Candle-CLI-Befehle der installierten OKX-Version prüfen.
2. Candle-Daten strukturiert einlesen.
3. Swing-Highs und Swing-Lows berechnen.
4. 4H-/1H-Bias implementieren.
5. Liquidity Sweep hinzufügen.
6. BOS, FVG und Fibonacci ergänzen.
7. Erst danach Demo-Orders.
