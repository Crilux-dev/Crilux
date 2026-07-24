from core.config import load_config
from core.engine import TradingEngine

def main() -> None:
    config = load_config()
    engine = TradingEngine(config)
    engine.run_once()

if __name__ == "__main__":
    main()
