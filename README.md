# QTS — Quantitative Trading System

A Python-based quantitative trading framework for A-share (沪深) and US stock strategy backtesting.

## Features

- **Dual-market data**: A-shares via AKShare, US stocks via yfinance
- **Custom backtesting engine**: Native support for A-share T+1 settlement, price limits (涨跌停), and stamp duty
- **Built-in strategies**: MA crossover, momentum, mean reversion, grid trading
- **Performance analytics**: Sharpe/Sortino/Calmar ratios, drawdown analysis, trade statistics
- **Visualization**: Equity curves, drawdown, monthly heatmaps, dashboards
- **Local caching**: Parquet-based data cache with TTL-based freshness

## Installation

```bash
pip install -r requirements.txt
```

For development:
```bash
pip install -r requirements.txt -e ".[dev]"
```

## Quick Start

```python
from qts.data.sources.akshare import AKShareSource
from qts.data.sources.base import DataRequest
from qts.engine.event_loop import BacktestEngine
from qts.strategy.builtin.ma_crossover import MACrossoverStrategy

# 1. Fetch data
source = AKShareSource()
df = source.fetch(DataRequest(
    symbol="000001",
    start_date="2023-01-01",
    end_date="2024-12-31",
))

# 2. Run backtest
engine = BacktestEngine(market="ashare", initial_cash=1_000_000)
engine.add_data("000001", df)
engine.add_strategy(MACrossoverStrategy, fast=5, slow=20, symbol="000001")
result = engine.run()

# 3. View results
print(result.summary())
result.plot()
```

## Project Structure

```
quant_trading/
├── config/              # YAML configuration files
├── qts/                 # Main package
│   ├── data/            # Data sources, caching, calendars
│   ├── engine/          # Backtesting engine (events, broker, portfolio)
│   ├── strategy/        # Strategy framework + built-in strategies
│   ├── analysis/        # Performance metrics and reports
│   ├── visualization/   # Charts and dashboards
│   └── adapters/        # External engine adapters (vectorbt)
├── notebooks/           # Jupyter notebooks
├── tests/               # pytest test suite
└── data_cache/          # Local cached market data
```

## Jupyter Notebooks

- `notebooks/01_data_exploration.ipynb` — Data fetching, validation, and caching
- `notebooks/02_strategy_backtest.ipynb` — Strategy development and backtesting workflow

## Testing

```bash
pytest tests/ -v
```

## License

MIT
