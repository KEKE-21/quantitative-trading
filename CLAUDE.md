# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Key commands

```bash
# Web dashboard (primary development entry point)
py -3.12 web_app.py --synthetic     # Synthetic data, fast startup (default)
py -3.12 web_app.py                 # Real AKShare data on port 5000

# Export standalone offline dashboard HTML
py -3.12 export_dashboard.py --synthetic

# Run backtest scripts
py -3.12 run_live_backtest.py       # Real data backtest with AshareSwingStrategy
py -3.12 run_ashare_swing.py        # Synthetic data backtest of the same
py -3.12 run_visualization.py       # Multi-strategy comparison + matplotlib output

# Tests (pytest)
pytest tests/ -v

# Stock data exploration
jupyter notebook notebooks/
```

## Architecture

The project is a quantitative trading backtesting framework centered on an **event-driven engine**. All code lives under the `qts/` package.

### Backtest engine flow

`BacktestEngine` (`qts/engine/event_loop.py`) orchestrates the backtest in a single pass through time:

1. **DataFeed** iterates through all bars chronologically, emitting a `MarketEvent` per bar
2. **Strategy.next(event)** receives the MarketEvent and optionally returns `SignalEvent`(s)
3. **Engine._signal_to_orders()** converts signals to `OrderEvent`s with position sizing (hardcoded 20% NAV allocation per BUY)
4. **Broker.place_order()** simulates fills (respecting T+1, price limits, stamp duty, commission)
5. **Portfolio.update()** marks to market, computes NAV and daily returns
6. Returns **BacktestResult** (`qts/engine/result.py`) with equity curve, trade log, and computed metrics

The engine supports only **one strategy per run**. Multi-strategy comparison requires separate runs.

### Strategy lifecycle

All strategies extend `BaseStrategy` (`qts/strategy/base.py`):

- `params` class attribute → merged with constructor kwargs → set as instance attributes
- `init()` — called once before the loop; pre-compute indicators
- `next(event)` — called on every bar; return `SignalEvent` or `None`
- `on_fill(fill)` — optional callback when a fill is confirmed
- `get_data(symbol, lookback)` — access historical OHLCV through the DataFeed

Strategies are registered in `qts/strategy/builtin/__init__.py` as `STRATEGY_REGISTRY`. Each entry has:
- `class`, `display_name`, `description`, `default_params`
- `is_multi_stock` / `needs_index` flags for engine data preparation
- `param_meta` dict describing each parameter's type (`int`, `float`, `pct`, `bool`, `string`), label, min/max, and optional `show_if` for conditional visibility in the parameter UI

**Built-in strategies (6 total):**

| ID | Strategy | Key features |
|----|----------|-------------|
| `ashare_swing` | A股散户波段策略 | Multi-stock, needs CSI300 index, 5 buy rules + 5 sell rules |
| `ma_crossover` | 双均线交叉策略 | Golden/death cross + stop-loss + trailing stop |
| `momentum` | 动量策略 | N-day return threshold signals |
| `mean_reversion` | 均值回归策略 | Bollinger Bands + RSI + stop-loss + profit target + time exit |
| `grid_trading` | 网格交易策略 | Price grid with layered orders |
| `kdj_ma_strategy` | KDJ+均线共振策略 | KDJ golden/death cross in oversold/overbought zones + MA filter |

### Data sources

Two approaches coexist (be aware of this when adding data fetching):

1. **`web_app.py` helper functions** — `_fetch_stock_akshare()` / `_fetch_index_akshare()` using `ak.stock_zh_a_daily()` with `adjust='qfq'`. Used by the web dashboard and export script. Stock pool: 28 A-share stocks across all major sectors.

2. **`qts.data.sources.akshare.AKShareSource`** — adapter class implementing `AbstractDataSource`. Uses `ak.stock_zh_a_hist()`. Provides `fetch(DataRequest)` and `stock_list()` methods (used for `/api/stock/search`).

For new features, prefer approach #1 for simple single-stock data and approach #2 when you need the stock list or the abstraction layer.

`END_DATE` is dynamic (`datetime.now()`) — both backtests and K-line queries automatically cover the latest trading day.

### Indicators

Python (`qts/strategy/indicators.py`): `sma`, `ema`, `macd`, `rsi`, `bollinger_bands`, `atr`, `obv`, `kdj`, `crossover`, `crossunder`. All operate on numpy arrays with vectorized performance.

JavaScript (in `INDEX_HTML`): `calcSMA`, `calcEMA`, `calcMACD`, `calcRSI`, `calcKDJ`, `calcBOLL`. Client-side implementations mirror the Python logic for real-time K-line chart rendering.

### Web dashboard

`web_app.py` is a single-file Flask application (~2700 lines). The entire frontend (HTML, CSS, JS, ECharts) is inlined as `INDEX_HTML`.

**Tabs and panels:**

- **回测仪表盘** (`#tab-backtest`): metric cards, equity curve + drawdown, risk gauges (max DD / Sharpe), monthly returns heatmap, daily returns histogram, rolling Sharpe, trade history table
  - **策略参数面板**: click "参数" button to open dynamic form generated from `param_meta`; supports conditional field visibility (`show_if`)
  - **策略对比**: checkbox-based strategy selection → equity overlay chart + side-by-side metrics table with best/worst highlighting

- **实时行情** (`#tab-quotes`):
  - **市场概览**: 5 major index snapshots + 28-stock pool sorted by change %, click to load K-line (data from `/api/market/overview`)
  - **搜索**: autocomplete with keyboard nav (`ArrowUp/Down/Enter/Escape`), `Ctrl+K` shortcut
  - **K线图**: 5-panel ECharts layout — candlestick + BOLL overlay (42%), volume (8%), MACD (9%), KDJ (7%), RSI with 30/70 reference lines (7%). 800px height, x-axis linked dataZoom
  - **自选股**: localStorage-persisted watchlist (`qts_watchlist`), star buttons in search dropdown, price refresh from K-line API
  - **日期控制**: 1月/3月/6月/1年/年初至今/全部 shortcuts

**API endpoints:**

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/` | Serves the single-page frontend |
| GET | `/api/summary` | Performance metrics + data source info |
| GET | `/api/strategies` | Strategy list with `param_meta` |
| POST | `/api/backtest` | Run backtest (optional `params` override defaults; custom params skip cache) |
| GET | `/api/equity` | Equity curve + drawdown arrays |
| GET | `/api/monthly` | Year×month returns matrix for heatmap |
| GET | `/api/trades` | Fill history as JSON array |
| GET | `/api/daily_returns` | Daily return percentages |
| GET | `/api/rolling_sharpe` | Rolling Sharpe (min(252, N/2) window) |
| GET | `/api/stocks` | Symbol→name mapping for current pool |
| GET | `/api/stock/search?q=` | Top 20 A-share matches by code/name |
| GET | `/api/stock/<code>/kline?start=&end=` | OHLCV data for candlestick chart |
| GET | `/api/market/overview` | 5 indices + 28 stocks latest prices from AKShare |
| POST | `/api/compare` | Multi-strategy comparison: `{strategy_ids: [...], params: {}}` |

### A-share market conventions

- **T+1 settlement**: cannot sell shares bought on the same day
- **Price limits**: ±10% main board, ±20% ChiNext/STAR (`qts/engine/constraints.py`)
- **Stamp duty**: 0.05% on sell only; **Commission**: 0.025%, min 5 CNY (`config/brokers.yaml`)
- Stock codes: `sh` prefix for 60xxxx/68xxxx, `sz` prefix for 00xxxx/30xxxx
- CSI300 (`000300`) is the standard benchmark index
