"""QTS Web Dashboard — Flask backend.

Provides JSON API endpoints for the interactive web frontend.
Fetches real A-share market data via AKShare, runs backtest on startup,
and serves all metrics, equity curves, trade history, and monthly returns.

Usage:
    py -3.12 web_app.py                # Real data (default)
    py -3.12 web_app.py --synthetic    # Synthetic fallback data
    Then open http://127.0.0.1:5000
"""

import sys
sys.path.insert(0, '.')

import logging
import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from flask import Flask, jsonify, render_template_string, request

from qts.engine.event_loop import BacktestEngine
from qts.strategy.builtin import STRATEGY_REGISTRY
from qts.analysis.metrics import all_metrics
from qts.analysis.returns import monthly_returns

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

# -- Cache --
_current_result = None
_current_strategy_id = "ashare_swing"
_result_cache: dict[str, object] = {}
_raw_data_cache: dict | None = None
_data_source = "synthetic"  # "real" or "synthetic"
_stock_names: dict[str, str] = {}

# -- Real stock pool (representative A-share stocks across sectors) --
STOCK_POOL = {
    # 金融
    '000001': '平安银行', '600036': '招商银行', '601318': '中国平安',
    # 消费
    '600519': '贵州茅台', '000858': '五粮液', '002304': '洋河股份',
    '600887': '伊利股份', '000568': '泸州老窖',
    # 科技
    '300750': '宁德时代', '002230': '科大讯飞', '002415': '海康威视',
    '688981': '中芯国际', '300124': '汇川技术', '002049': '紫光国微',
    # 新能源
    '002594': '比亚迪', '601012': '隆基绿能', '300274': '阳光电源',
    # 医药
    '600276': '恒瑞医药', '300760': '迈瑞医疗', '000538': '云南白药',
    # 地产基建
    '600048': '保利发展', '601668': '中国建筑',
    # 有色/资源
    '601899': '紫金矿业', '600585': '海螺水泥',
    # 其他行业
    '601888': '中国中免', '300059': '东方财富',
    '002714': '牧原股份', '000002': '万科A',
}

from datetime import datetime
START_DATE = '2021-01-01'
END_DATE = datetime.now().strftime('%Y-%m-%d')


# ═══════════════════════════════════════════════════════════════
#  Real data fetching via AKShare
# ═══════════════════════════════════════════════════════════════

def _fetch_index_akshare(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Fetch CSI300 index daily data from AKShare."""
    import akshare as ak
    raw = ak.stock_zh_index_daily(symbol=symbol)
    raw['date'] = pd.to_datetime(raw['date'])
    raw = raw[(raw['date'] >= start) & (raw['date'] <= end)]
    raw['amount'] = raw.get('amount', raw['close'] * raw['volume'])
    return raw[['date', 'open', 'high', 'low', 'close', 'volume', 'amount']].reset_index(drop=True)


def _fetch_stock_akshare(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Fetch individual stock daily data (前复权) from AKShare."""
    import akshare as ak

    if symbol.startswith(('60', '68')):
        full_symbol = f'sh{symbol}'
    else:
        full_symbol = f'sz{symbol}'

    start_fmt = start.replace('-', '')
    end_fmt = end.replace('-', '')

    raw = ak.stock_zh_a_daily(
        symbol=full_symbol,
        start_date=start_fmt,
        end_date=end_fmt,
        adjust='qfq',
    )
    raw['date'] = pd.to_datetime(raw['date'])
    raw = raw[(raw['date'] >= start) & (raw['date'] <= end)]
    raw['volume'] = raw['volume'].astype(float)
    if 'amount' not in raw.columns:
        raw['amount'] = raw['close'] * raw['volume']

    result = raw[['date', 'open', 'high', 'low', 'close', 'volume', 'amount']].copy()
    result = result.sort_values('date').reset_index(drop=True)
    return result


def _fetch_real_data():
    """Fetch real market data from AKShare. Returns (index_df, stock_map, names_map)."""
    logger.info("正在从 AKShare 拉取真实行情数据...")

    logger.info("  获取沪深300指数 (%s ~ %s)...", START_DATE, END_DATE)
    index_df = _fetch_index_akshare('sh000300', START_DATE, END_DATE)
    logger.info("  沪深300: %d 条 (%s ~ %s)", len(index_df),
                index_df['date'].iloc[0].date(), index_df['date'].iloc[-1].date())

    stock_data: dict[str, pd.DataFrame] = {}
    names: dict[str, str] = {}
    success = 0
    for code, name in STOCK_POOL.items():
        try:
            df = _fetch_stock_akshare(code, START_DATE, END_DATE)
            stock_data[code] = df
            names[code] = name
            success += 1
        except Exception as exc:
            logger.warning("  %s %s: 拉取失败 — %s", code, name, str(exc)[:80])

    logger.info("  股票数据: %d/%d 只成功", success, len(STOCK_POOL))
    return index_df, stock_data, names


# ═══════════════════════════════════════════════════════════════
#  Synthetic data fallback
# ═══════════════════════════════════════════════════════════════

def _generate_synthetic_data():
    """Generate synthetic trending OHLCV data matching the A-share swing strategy."""
    np.random.seed(123)
    end_dt = pd.Timestamp(END_DATE)
    dates = pd.date_range(START_DATE, end_dt, freq='B')
    n = len(dates)

    def make_trending_stock(start_price, trends):
        close = np.zeros(n)
        close[0] = start_price
        segment = np.zeros(n, dtype=int)
        for seg_start, seg_end, drift, vol in trends:
            seg_len = seg_end - seg_start
            returns = np.random.randn(seg_len) * vol + drift
            segment[seg_start:seg_end] = 1
            for i in range(seg_start, seg_end):
                idx = i - seg_start
                if i > 0:
                    close[i] = close[i - 1] * (1 + returns[idx])
        for i in range(1, n):
            if segment[i] == 0:
                close[i] = close[i - 1] * (1 + np.random.randn() * 0.01)
        close = np.maximum(close, start_price * 0.3)
        return close

    def make_ohlcv(dates_arr, close_array, base_vol=200000):
        nrows = len(close_array)
        open_px = np.zeros(nrows)
        high_px = np.zeros(nrows)
        low_px = np.zeros(nrows)
        volume = np.zeros(nrows)
        daily_ret = np.zeros(nrows)
        daily_ret[1:] = close_array[1:] / close_array[:-1] - 1
        for i in range(nrows):
            if i == 0:
                open_px[i] = close_array[i] * (1 + np.random.randn() * 0.003)
            else:
                open_px[i] = close_array[i - 1] * (1 + np.random.randn() * 0.005)
            high_px[i] = max(open_px[i], close_array[i]) + abs(np.random.randn() * close_array[i] * 0.008)
            low_px[i] = min(open_px[i], close_array[i]) - abs(np.random.randn() * close_array[i] * 0.008)
            if i > 0 and abs(daily_ret[i]) > 0.02:
                volume[i] = base_vol * (3 + np.random.rand() * 5)
            else:
                volume[i] = base_vol * (0.5 + np.random.rand())
        return pd.DataFrame({
            'date': dates_arr,
            'open': open_px,
            'high': high_px,
            'low': low_px,
            'close': close_array,
            'volume': volume.astype(int),
            'amount': close_array * volume,
        })

    stock_a_close = make_trending_stock(30, [
        (0, 60, 0.003, 0.012), (60, 130, 0.005, 0.010),
        (130, 170, -0.001, 0.012), (170, 250, 0.004, 0.010),
        (250, 350, -0.002, 0.015), (350, 420, 0.001, 0.013),
        (420, 520, 0.003, 0.011), (520, 650, -0.001, 0.013),
        (650, 780, 0.002, 0.012),
    ])
    stock_a = make_ohlcv(dates, stock_a_close, base_vol=300000)

    index_close = make_trending_stock(5000, [
        (0, 240, 0.0008, 0.006), (240, 490, -0.0012, 0.008),
        (490, 780, -0.0001, 0.007),
    ])
    index_data = make_ohlcv(dates, index_close, base_vol=5000000)

    stock_b_close = make_trending_stock(50, [
        (0, 200, 0.0015, 0.009), (200, 450, -0.0008, 0.010),
        (450, 780, 0.0008, 0.009),
    ])
    stock_b = make_ohlcv(dates, stock_b_close)

    return index_data, {'TEST01': stock_a, 'TEST02': stock_b}, {'TEST01': '测试A', 'TEST02': '测试B'}


# ═══════════════════════════════════════════════════════════════
#  Backtest runner
# ═══════════════════════════════════════════════════════════════

def _get_raw_data():
    """Fetch or return cached raw market data (AKShare or synthetic)."""
    global _raw_data_cache, _data_source
    if _raw_data_cache is not None:
        return _raw_data_cache
    try:
        index_data, stock_map, names = _fetch_real_data()
        _data_source = "real"
    except Exception as exc:
        logger.warning("真实数据拉取失败, 使用模拟数据: %s", str(exc)[:100])
        index_data, stock_map, names = _generate_synthetic_data()
        _data_source = "synthetic"
    _raw_data_cache = {
        'index_df': index_data,
        'stock_map': stock_map,
        'names': names,
    }
    return _raw_data_cache


def _run_backtest_for_strategy(strategy_id: str, params: dict | None = None):
    """Run a backtest for a specific strategy type."""
    info = STRATEGY_REGISTRY[strategy_id]
    strategy_cls = info['class']
    merged_params = {**info['default_params']}
    if params:
        merged_params.update(params)

    raw = _get_raw_data()
    stock_map = raw['stock_map']
    index_df = raw['index_df']
    names = raw['names']
    global _stock_names
    _stock_names = names

    engine = BacktestEngine(market='ashare', initial_cash=200_000)

    if info['needs_index']:
        engine.add_data('000300', index_df)

    if info['is_multi_stock']:
        for code, df in stock_map.items():
            engine.add_data(code, df)
    else:
        first_code = list(stock_map.keys())[0]
        merged_params['symbol'] = merged_params.get('symbol', '') or first_code
        engine.add_data(first_code, stock_map[first_code])

    engine.add_strategy(strategy_cls, **merged_params)
    logger.info("正在运行策略回测: %s (%s)", info['display_name'], strategy_id)
    result = engine.run()
    logger.info("策略 %s 回测完成, 最终净值=%.2f", strategy_id,
                result.portfolio_df['nav'].iloc[-1])
    return result


def get_result():
    """Return the current strategy's backtest result."""
    global _current_result
    if _current_result is None:
        _current_result = _run_backtest_for_strategy(_current_strategy_id)
        _result_cache[_current_strategy_id] = _current_result
    return _current_result


# ── API Endpoints ──────────────────────────────────────────────


@app.route('/api/summary')
def api_summary():
    """Key performance metrics as JSON."""
    r = get_result()
    returns = r.daily_returns
    nav = r.equity_curve
    pnls = r._round_trip_pnls()
    m = all_metrics(returns, nav, pnls)
    # Add benchmark comparison fields
    m['market'] = r.market.upper()
    m['initial_cash'] = r.initial_cash
    m['final_nav'] = float(r.portfolio_df['nav'].iloc[-1]) if not r.portfolio_df.empty else r.initial_cash
    start_d = str(r.portfolio_df['date'].iloc[0].date()) if not r.portfolio_df.empty else ''
    end_d = str(r.portfolio_df['date'].iloc[-1].date()) if not r.portfolio_df.empty else ''
    m['period_start'] = start_d
    m['period_end'] = end_d
    m['data_source'] = _data_source
    m['strategy_id'] = _current_strategy_id
    m['strategy_name'] = STRATEGY_REGISTRY[_current_strategy_id]['display_name']
    return jsonify(m)


@app.route('/api/strategies')
def api_strategies():
    """List available strategies with metadata."""
    result = []
    for sid, info in STRATEGY_REGISTRY.items():
        result.append({
            'id': sid,
            'display_name': info['display_name'],
            'description': info['description'],
            'default_params': info['default_params'],
            'param_meta': info.get('param_meta', {}),
        })
    return jsonify(result)


@app.route('/api/backtest', methods=['POST'])
def api_backtest():
    """Run backtest for a selected strategy (with optional custom params)."""
    global _current_result, _current_strategy_id
    data = request.get_json(silent=True) or {}
    strategy_id = data.get('strategy_id', 'ashare_swing')
    custom_params = data.get('params')
    if strategy_id not in STRATEGY_REGISTRY:
        return jsonify({'error': f'Unknown strategy: {strategy_id}'}), 400

    # Only use cache if no custom params
    if not custom_params and strategy_id in _result_cache:
        logger.info("从缓存加载策略: %s", strategy_id)
        _current_result = _result_cache[strategy_id]
        _current_strategy_id = strategy_id
        return jsonify({'success': True, 'strategy_id': strategy_id, 'cached': True})

    try:
        result = _run_backtest_for_strategy(strategy_id, custom_params)
    except Exception as exc:
        logger.exception("回测失败: %s", str(exc))
        return jsonify({'error': str(exc)}), 500

    if not custom_params:
        _result_cache[strategy_id] = result
    _current_result = result
    _current_strategy_id = strategy_id
    return jsonify({'success': True, 'strategy_id': strategy_id, 'cached': False})


@app.route('/api/stocks')
def api_stocks():
    """Stock pool with names."""
    return jsonify(_stock_names)


# ── Stock search & K-line data ──────────────────────────────────

_stock_source = None
_stock_list_all: list | None = None
_stock_list_ts: float = 0


def _is_trading_hours() -> bool:
    """Check if we're in A-share trading hours (Mon-Fri 9:30-15:00 Beijing time)."""
    now = datetime.now()
    if now.weekday() >= 5:
        return False
    t = now.hour * 60 + now.minute
    return 570 <= t <= 900  # 9:30-15:00


def _get_cached_stock_list() -> list:
    """Fetch and cache the full A-share stock list."""
    global _stock_source, _stock_list_all, _stock_list_ts
    now = time.time()
    ttl = 300 if _is_trading_hours() else 3600
    if _stock_list_all is not None and (now - _stock_list_ts) < ttl:
        return _stock_list_all
    if _stock_source is None:
        from qts.data.sources.akshare import AKShareSource
        _stock_source = AKShareSource()
    logger.info("正在获取A股股票列表...")
    _stock_list_all = _stock_source.stock_list()
    _stock_list_ts = now
    logger.info("获取到 %d 只股票", len(_stock_list_all))
    return _stock_list_all


def _resolve_stock_name(code: str) -> str:
    """Look up stock name from cached stock list."""
    try:
        stocks = _get_cached_stock_list()
        for s in stocks:
            if s.symbol == code:
                return s.name
    except Exception:
        pass
    return code


@app.route('/api/stock/search')
def api_stock_search():
    """Search A-share stocks by code or name. Returns top 20 matches."""
    q = request.args.get('q', '').strip()
    if not q or len(q) < 1:
        return jsonify([])
    try:
        stocks = _get_cached_stock_list()
    except Exception as exc:
        logger.warning("获取股票列表失败: %s", str(exc)[:80])
        return jsonify({'error': '获取股票列表失败'}), 500

    q_lower = q.lower()
    code_matches = []
    name_matches = []
    for s in stocks:
        if q_lower in s.symbol.lower():
            code_matches.append({'symbol': s.symbol, 'name': s.name, 'exchange': s.exchange or ''})
        elif q_lower in s.name.lower():
            name_matches.append({'symbol': s.symbol, 'name': s.name, 'exchange': s.exchange or ''})

    code_matches.sort(key=lambda x: (not x['symbol'].lower().startswith(q_lower), x['symbol']))
    name_matches.sort(key=lambda x: x['symbol'])
    results = (code_matches + name_matches)[:20]
    return jsonify(results)


@app.route('/api/stock/<code>/kline')
def api_stock_kline(code):
    """Fetch daily K-line data for a stock code."""
    now = datetime.now()
    default_start = (now - timedelta(days=365)).strftime('%Y-%m-%d')
    default_end = now.strftime('%Y-%m-%d')
    start = request.args.get('start', default_start)
    end = request.args.get('end', default_end)

    try:
        df = _fetch_stock_akshare(code, start, end)
    except Exception as exc:
        logger.warning("获取K线数据失败 %s: %s", code, str(exc)[:100])
        return jsonify({'error': f'获取 {code} K线数据失败: {str(exc)[:100]}'}), 500

    if df.empty:
        return jsonify({'error': f'{code} 暂无数据', 'empty': True}), 200

    name = _resolve_stock_name(code)
    dates = [str(d.date()) for d in df['date']]
    ohlc = []
    for _, row in df.iterrows():
        ohlc.append([
            float(row['open']),
            float(row['close']),
            float(row['low']),
            float(row['high']),
        ])
    volumes = [int(v) for v in df['volume']]

    return jsonify({
        'code': code,
        'name': name,
        'dates': dates,
        'ohlc': ohlc,
        'volumes': volumes,
    })


@app.route('/api/market/overview')
def api_market_overview():
    """Market overview: major indices snapshot + stock pool latest prices."""
    try:
        import akshare as ak

        # Fetch latest index data using daily endpoints (last 5 days to get latest)
        index_configs = [
            ('sh000001', '上证指数'),
            ('sz399001', '深证成指'),
            ('sh000300', '沪深300'),
            ('sz399006', '创业板指'),
            ('sh000688', '科创50'),
        ]
        indices = []
        today_str = datetime.now().strftime('%Y-%m-%d')
        week_ago = (datetime.now() - timedelta(days=10)).strftime('%Y-%m-%d')
        for idx_code, idx_name in index_configs:
            try:
                idx_df = _fetch_index_akshare(idx_code, week_ago, today_str)
                if not idx_df.empty:
                    last = idx_df.iloc[-1]
                    prev = idx_df.iloc[-2] if len(idx_df) > 1 else last
                    change_pct = (last['close'] - prev['close']) / prev['close'] * 100
                    indices.append({
                        'name': idx_name,
                        'code': idx_code.replace('sh', '').replace('sz', ''),
                        'close': round(float(last['close']), 2),
                        'change_pct': round(float(change_pct), 2),
                    })
            except Exception as e:
                logger.warning("获取指数 %s 失败: %s", idx_name, str(e)[:60])

        # Latest prices for stock pool
        stocks = []
        for code, name in STOCK_POOL.items():
            try:
                df = _fetch_stock_akshare(code, week_ago, today_str)
                if not df.empty:
                    last = df.iloc[-1]
                    prev = df.iloc[-2] if len(df) > 1 else last
                    change_pct = (last['close'] - prev['close']) / prev['close'] * 100
                    stocks.append({
                        'code': code,
                        'name': name,
                        'close': round(float(last['close']), 2),
                        'change_pct': round(float(change_pct), 2),
                        'volume': int(last['volume']),
                        'date': str(df['date'].iloc[-1].date()),
                    })
            except Exception:
                pass

        return jsonify({
            'indices': indices,
            'stocks': stocks,
            'updated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'data_source': 'AKShare',
        })
    except Exception as exc:
        return jsonify({'error': str(exc)}), 500


@app.route('/api/equity')
def api_equity():
    """Equity curve + drawdown series as JSON arrays."""
    r = get_result()
    df = r.portfolio_df.set_index('date')
    nav = df['nav']
    peak = nav.cummax()
    dd = (nav - peak) / peak
    dates = [str(d.date()) for d in nav.index]
    return jsonify({
        'dates': dates,
        'nav': [float(v) for v in nav.values],
        'drawdown': [float(v) for v in dd.values],
    })


@app.route('/api/monthly')
def api_monthly():
    """Monthly returns matrix (year x month) for heatmap."""
    r = get_result()
    daily_ret = r.daily_returns
    monthly = monthly_returns(daily_ret)
    if len(monthly) == 0:
        return jsonify({'years': [], 'months': [], 'data': []})
    monthly_df = monthly.reset_index()
    monthly_df['year'] = monthly_df['date'].dt.year
    monthly_df['month'] = monthly_df['date'].dt.month
    pivot = monthly_df.pivot(index='year', columns='month', values='daily_return')
    years = [int(y) for y in pivot.index.tolist()]
    months = [int(m) for m in pivot.columns.tolist()]
    data = []
    for yi, year in enumerate(years):
        for mi, month in enumerate(months):
            val = pivot.iloc[yi, mi]
            if not pd.isna(val):
                data.append([yi, mi, round(float(val) * 100, 2)])
    return jsonify({'years': years, 'months': months, 'data': data})


@app.route('/api/trades')
def api_trades():
    """Trade history as JSON array."""
    r = get_result()
    trades = r.trades_df
    if trades.empty:
        return jsonify([])
    result = []
    for _, t in trades.iterrows():
        result.append({
            'timestamp': str(t['timestamp']),
            'symbol': t['symbol'],
            'direction': t['direction'],
            'quantity': int(t['quantity']),
            'price': float(t['price']),
            'turnover': float(t['turnover']),
            'commission': float(t['commission']),
        })
    return jsonify(result)


@app.route('/api/daily_returns')
def api_daily_returns():
    """Daily returns for histogram."""
    r = get_result()
    rets = r.daily_returns.dropna()
    return jsonify([round(float(v) * 100, 4) for v in rets.values])


@app.route('/api/compare', methods=['POST'])
def api_compare():
    """Run multiple strategies and return comparison data."""
    data = request.get_json(silent=True) or {}
    strategy_ids = data.get('strategy_ids', ['ashare_swing'])
    custom_params = data.get('params', {})

    results = {}
    for sid in strategy_ids:
        if sid not in STRATEGY_REGISTRY:
            continue
        info = STRATEGY_REGISTRY[sid]
        # Run or use cache
        sp = custom_params.get(sid)
        if not sp and sid in _result_cache:
            result = _result_cache[sid]
        else:
            result = _run_backtest_for_strategy(sid, sp)

        returns = result.daily_returns
        nav = result.equity_curve
        pnls = result._round_trip_pnls()
        m = all_metrics(returns, nav, pnls)

        # Equity curve
        df = result.portfolio_df.set_index('date')
        nav_series = df['nav']
        dates = [str(d.date()) for d in nav_series.index]

        results[sid] = {
            'name': info['display_name'],
            'metrics': m,
            'equity': {
                'dates': dates,
                'nav': [float(v) for v in nav_series.values],
            },
            'total_trades': len(result.fills),
        }

    return jsonify({'strategies': results})


@app.route('/api/rolling_sharpe')
def api_rolling_sharpe():
    """Rolling Sharpe ratio (252-day window)."""
    r = get_result()
    from qts.analysis.returns import rolling_sharpe
    daily_ret = r.daily_returns
    window = min(252, len(daily_ret) // 2)
    roll = rolling_sharpe(daily_ret, window=window).dropna()
    dates = [str(d.date()) for d in roll.index]
    return jsonify({'dates': dates, 'values': [round(float(v), 4) for v in roll.values]})


# ── Frontend ───────────────────────────────────────────────────

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>QTS — 量化交易系统仪表盘</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.0/dist/echarts.min.js"></script>
<style>
  :root {
    --bg: #f0f2f5;
    --card-bg: #ffffff;
    --text: #1a1a2e;
    --text-secondary: #6c757d;
    --primary: #1f77b4;
    --danger: #dc3545;
    --success: #198754;
    --warning: #ff7f0e;
    --border: #e8eaed;
    --shadow: 0 1px 3px rgba(0,0,0,0.06), 0 1px 2px rgba(0,0,0,0.04);
    --radius: 12px;
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  .header {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    color: #fff;
    padding: 1.5rem 2rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.15);
  }
  .header h1 {
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: -0.02em;
  }
  .header .subtitle {
    font-size: 0.85rem;
    opacity: 0.7;
    margin-top: 0.25rem;
  }
  .container { max-width: 1440px; margin: 0 auto; padding: 1.5rem 2rem; }

  /* Metric cards */
  .metric-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
  }
  .metric-card {
    background: var(--card-bg);
    border-radius: var(--radius);
    padding: 1.2rem 1.5rem;
    box-shadow: var(--shadow);
    transition: transform 0.15s;
  }
  .metric-card:hover { transform: translateY(-2px); }
  .metric-label {
    font-size: 0.78rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.35rem;
  }
  .metric-value {
    font-size: 1.6rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }
  .metric-value.positive { color: var(--success); }
  .metric-value.negative { color: var(--danger); }
  .metric-value.neutral { color: var(--primary); }
  .metric-sub {
    font-size: 0.75rem;
    color: var(--text-secondary);
    margin-top: 0.2rem;
  }

  /* Chart panels */
  .panel {
    background: var(--card-bg);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    margin-bottom: 1.5rem;
    overflow: hidden;
  }
  .panel-header {
    padding: 1rem 1.5rem;
    border-bottom: 1px solid var(--border);
    font-weight: 600;
    font-size: 0.95rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .panel-body { padding: 0.5rem; }
  .chart { width: 100%; height: 420px; }

  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.5rem;
  }
  .grid-3 {
    display: grid;
    grid-template-columns: 2fr 1fr;
    gap: 1.5rem;
  }

  /* Trade table */
  .trade-table-wrap {
    max-height: 400px;
    overflow-y: auto;
  }
  .trade-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
  }
  .trade-table th {
    position: sticky;
    top: 0;
    background: #f8f9fa;
    padding: 0.6rem 0.8rem;
    text-align: left;
    font-weight: 600;
    border-bottom: 2px solid var(--border);
    font-size: 0.75rem;
    color: var(--text-secondary);
    text-transform: uppercase;
  }
  .trade-table td {
    padding: 0.5rem 0.8rem;
    border-bottom: 1px solid var(--border);
  }
  .trade-table tr:hover td { background: #f8f9fa; }
  .badge {
    display: inline-block;
    padding: 0.15em 0.55em;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 600;
  }
  .badge-buy { background: #d4edda; color: #155724; }
  .badge-sell { background: #f8d7da; color: #721c24; }
  .number { font-variant-numeric: tabular-nums; }

  /* Loading / error states */
  .loading {
    display: flex;
    align-items: center;
    justify-content: center;
    height: 200px;
    color: var(--text-secondary);
    font-size: 0.9rem;
  }
  .error-state {
    background: #fff3cd;
    color: #856404;
    padding: 1rem 1.5rem;
    border-radius: var(--radius);
    margin-bottom: 1rem;
    font-size: 0.85rem;
  }

  /* Loading overlay */
  #loadingOverlay {
    display: none;
    position: fixed;
    top: 0; left: 0; width: 100%; height: 100%;
    background: rgba(0,0,0,0.4);
    z-index: 9999;
    align-items: center;
    justify-content: center;
    flex-direction: column;
  }
  #loadingOverlay.active { display: flex; }
  .loading-spinner {
    width: 48px; height: 48px;
    border: 4px solid rgba(255,255,255,0.3);
    border-top-color: #fff;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  .loading-text { color: #fff; margin-top: 1rem; font-size: 0.9rem; }

  /* Tab navigation */
  .tab-nav {
    display: flex; gap: 0; margin-bottom: 1.5rem;
    border-bottom: 2px solid var(--border);
  }
  .tab-btn {
    padding: 0.6rem 1.5rem; border: none; background: transparent;
    font-size: 0.95rem; font-weight: 500; color: var(--text-secondary);
    cursor: pointer; border-bottom: 2px solid transparent;
    margin-bottom: -2px; transition: color 0.15s, border-color 0.15s;
  }
  .tab-btn.active { color: var(--primary); border-bottom-color: var(--primary); font-weight: 600; }
  .tab-btn:hover { color: var(--primary); }
  .tab-content { display: none; }
  .tab-content.active { display: block; }

  /* Search bar */
  .search-bar {
    display: flex; gap: 1rem; align-items: center;
    margin-bottom: 1rem; flex-wrap: wrap;
  }
  .search-input-wrap { position: relative; flex: 1; min-width: 250px; }
  .search-input-wrap input {
    width: 100%; padding: 0.6rem 1rem; border: 1px solid var(--border);
    border-radius: 8px; font-size: 0.9rem;
  }
  .search-dropdown {
    position: absolute; top: 100%; left: 0; right: 0;
    background: var(--card-bg); border: 1px solid var(--border);
    border-radius: 0 0 8px 8px; max-height: 300px; overflow-y: auto;
    z-index: 100; display: none; box-shadow: 0 4px 12px rgba(0,0,0,0.1);
  }
  .search-dropdown.active { display: block; }
  .search-dropdown-item {
    padding: 0.5rem 1rem; cursor: pointer;
    border-bottom: 1px solid #f0f0f0;
    display: flex; justify-content: space-between; align-items: center;
  }
  .search-dropdown-item:hover { background: #f0f5ff; }
  .search-dropdown-item .stock-code { font-weight: 600; }
  .search-dropdown-item .stock-name { color: var(--text-secondary); font-size: 0.85rem; }
  .search-dropdown-item .stock-exchange { font-size: 0.7rem; color: #999; }

  /* Date controls */
  .date-controls {
    display: flex; gap: 0.5rem; align-items: center;
  }
  .date-controls input[type="date"] {
    padding: 0.4rem 0.6rem; border: 1px solid var(--border);
    border-radius: 6px; font-size: 0.85rem;
  }
  .btn-refresh {
    padding: 0.5rem 1.2rem; background: var(--primary); color: #fff;
    border: none; border-radius: 6px; font-size: 0.85rem;
    font-weight: 600; cursor: pointer;
  }
  .btn-refresh:disabled { opacity: 0.6; cursor: not-allowed; }
  .date-shortcuts { display: flex; gap: 0.3rem; }
  .date-shortcut {
    padding: 0.3rem 0.6rem; border: 1px solid var(--border);
    border-radius: 4px; background: var(--card-bg); font-size: 0.75rem;
    cursor: pointer; color: var(--text-secondary);
  }
  .date-shortcut:hover, .date-shortcut.active {
    background: var(--primary); color: #fff; border-color: var(--primary);
  }
  .no-data-hint {
    display: flex; align-items: center; justify-content: center;
    height: 300px; color: var(--text-secondary); font-size: 0.95rem;
  }

  /* Watchlist */
  .watchlist-panel {
    margin-bottom: 1rem;
    background: var(--card-bg);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    overflow: hidden;
  }
  .watchlist-header {
    display: flex; justify-content: space-between; align-items: center;
    padding: 0.5rem 1rem;
    border-bottom: 1px solid var(--border);
    font-weight: 600; font-size: 0.85rem;
  }
  .watchlist-count { font-weight: 400; color: var(--text-secondary); font-size: 0.78rem; }
  .watchlist-items {
    display: flex; flex-wrap: wrap; gap: 0.25rem;
    padding: 0.5rem; min-height: 36px; align-items: center;
  }
  .watchlist-empty { color: var(--text-secondary); font-size: 0.8rem; padding: 0.3rem 0.5rem; }
  .watchlist-tag {
    display: inline-flex; align-items: center; gap: 0.3rem;
    padding: 0.2rem 0.5rem; background: #f0f5ff;
    border-radius: 6px; font-size: 0.78rem; cursor: pointer;
    transition: background 0.15s; white-space: nowrap;
  }
  .watchlist-tag:hover { background: #dce8fc; }
  .watchlist-tag .tag-code { font-weight: 600; color: var(--primary); }
  .watchlist-tag .tag-name { color: var(--text-secondary); }
  .watchlist-tag .tag-price { font-weight: 500; font-size: 0.75rem; }
  .watchlist-tag .tag-remove {
    cursor: pointer; color: #999; font-size: 0.85rem;
    line-height: 1; padding: 0 0.1rem;
  }
  .watchlist-tag .tag-remove:hover { color: var(--danger); }
  .watchlist-tag .tag-star { color: #f5a623; font-size: 0.7rem; }
  .search-dropdown-item .star-btn {
    cursor: pointer; color: #ccc; font-size: 0.9rem; padding: 0 0.3rem;
    transition: color 0.15s;
  }
  .search-dropdown-item .star-btn:hover { color: #f5a623; }
  .search-dropdown-item .star-btn.watched { color: #f5a623; }
  .search-loading {
    padding: 0.8rem; text-align: center; color: var(--text-secondary);
    font-size: 0.8rem;
  }
  .search-hint {
    padding: 0.3rem 0.5rem; font-size: 0.7rem; color: var(--text-secondary);
    border-top: 1px solid var(--border); background: #fafafa;
  }

  /* Date controls enhanced */
  .date-sep { color: var(--text-secondary); font-size: 0.85rem; }

  /* Parameter panel */
  .params-panel {
    background: var(--card-bg);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    margin-bottom: 1.5rem;
    overflow: hidden;
  }
  .params-header {
    display: flex; justify-content: space-between; align-items: center;
    padding: 0.7rem 1.2rem;
    border-bottom: 1px solid var(--border);
    font-weight: 600; font-size: 0.9rem;
    background: #f8f9fa;
  }
  .params-body {
    padding: 1rem 1.2rem;
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
    gap: 0.8rem 1rem;
  }
  .param-field {
    display: flex; flex-direction: column; gap: 0.2rem;
  }
  .param-field label {
    font-size: 0.8rem; font-weight: 500; color: var(--text-secondary);
  }
  .param-field input, .param-field select {
    padding: 0.4rem 0.6rem;
    border: 1px solid var(--border);
    border-radius: 6px;
    font-size: 0.85rem;
  }
  .param-field input[type="checkbox"] {
    width: 18px; height: 18px; cursor: pointer;
  }
  .param-field .checkbox-row {
    display: flex; align-items: center; gap: 0.5rem;
  }
  .param-field input.pct-input {
    width: 100%;
  }
  .params-footer {
    padding: 0.6rem 1.2rem;
    border-top: 1px solid var(--border);
    display: flex; gap: 0.5rem; justify-content: flex-end;
    background: #f8f9fa;
  }
  .btn-secondary {
    padding: 0.4rem 1rem;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--card-bg);
    font-size: 0.82rem; cursor: pointer;
  }
  .btn-primary {
    padding: 0.4rem 1.2rem;
    border: none;
    border-radius: 6px;
    background: var(--primary);
    color: #fff;
    font-size: 0.82rem; font-weight: 600; cursor: pointer;
  }
  .param-field.cond-hidden { display: none; }

  /* Compare panel */
  .compare-header {
    display: flex; align-items: center; gap: 1rem; flex-wrap: wrap;
  }
  .compare-checkbox-label {
    font-size: 0.8rem; cursor: pointer;
    display: flex; align-items: center; gap: 0.25rem;
    white-space: nowrap;
  }
  .compare-chart { width: 100%; height: 400px; }
  .compare-table-wrap {
    max-height: 500px; overflow-y: auto; margin-top: 0.5rem;
  }
  .compare-table {
    width: 100%; border-collapse: collapse; font-size: 0.8rem;
  }
  .compare-table th, .compare-table td {
    padding: 0.4rem 0.6rem; border-bottom: 1px solid var(--border);
    text-align: center;
  }
  .compare-table th {
    position: sticky; top: 0; background: #f8f9fa; font-weight: 600;
    font-size: 0.72rem; color: var(--text-secondary);
  }
  .compare-table td:first-child {
    text-align: left; font-weight: 500;
    position: sticky; left: 0; background: var(--card-bg);
  }
  .compare-table .best { background: #d4edda; color: #155724; }
  .compare-table .worst { background: #f8d7da; color: #721c24; }
  .compare-table tr:hover td { background: #f0f5ff; }
  .compare-table tr:hover td:first-child { background: #f0f5ff; }

  /* Responsive */
  @media (max-width: 1024px) {
    .grid-2, .grid-3 { grid-template-columns: 1fr; }
    .metric-grid { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }
    .container { padding: 1rem; }
    .chart { height: 320px; }
  }
  @media (max-width: 640px) {
    .metric-grid { grid-template-columns: repeat(2, 1fr); }
    .header h1 { font-size: 1.2rem; }
  }
</style>
</head>
<body>

<div class="header">
  <h1>QTS · 量化交易系统</h1>
  <div class="subtitle" style="display:flex;align-items:center;flex-wrap:wrap;gap:0.5rem;">
    <span id="strategyLabel">--</span>
    <span style="opacity:0.5;">|</span>
    <select id="strategySelect" style="padding:0.3rem 0.5rem;border-radius:4px;border:1px solid rgba(255,255,255,0.3);background:rgba(255,255,255,0.1);color:#fff;font-size:0.82rem;">
      <option value="">加载中...</option>
    </select>
    <button id="btnRunBacktest" style="padding:0.3rem 0.8rem;border-radius:4px;background:#198754;color:#fff;border:none;font-size:0.82rem;cursor:pointer;font-weight:600;">运行回测</button>
    <span style="opacity:0.5;">|</span>
    <span id="periodSpan">--</span>
    <span id="dataSourceBadge" style="background:rgba(255,255,255,0.15);padding:2px 8px;border-radius:4px;margin-left:8px;font-size:0.78rem;">--</span>
  </div>
</div>

<div id="loadingOverlay">
  <div class="loading-spinner"></div>
  <div class="loading-text">正在运行回测...</div>
</div>

<div class="container">

  <div class="tab-nav">
    <button class="tab-btn active" data-tab="backtest">回测仪表盘</button>
    <button class="tab-btn" data-tab="quotes">实时行情</button>
  </div>

  <div id="tab-backtest" class="tab-content active">

  <!-- Metric cards -->
  <div class="metric-grid" id="metricCards">
    <div class="metric-card">
      <div class="metric-label">累计收益</div>
      <div class="metric-value neutral" id="mTotalReturn">--</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">年化收益</div>
      <div class="metric-value neutral" id="mAnnReturn">--</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">夏普比率</div>
      <div class="metric-value neutral" id="mSharpe">--</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">最大回撤</div>
      <div class="metric-value negative" id="mMaxDD">--</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">胜率</div>
      <div class="metric-value neutral" id="mWinRate">--</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">盈亏比</div>
      <div class="metric-value neutral" id="mProfitFactor">--</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">总交易数</div>
      <div class="metric-value neutral" id="mTotalTrades">--</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">最终净值</div>
      <div class="metric-value neutral" id="mFinalNav">--</div>
    </div>
  </div>

  <!-- Strategy parameters panel -->
  <div class="params-panel" id="paramsPanel" style="display:none;">
    <div class="params-header">
      <span id="paramsStrategyName">策略参数</span>
      <button id="btnCloseParams" style="background:none;border:none;font-size:1.2rem;cursor:pointer;color:var(--text-secondary);">&times;</button>
    </div>
    <div class="params-body" id="paramsBody"></div>
    <div class="params-footer">
      <button id="btnResetParams" class="btn-secondary">恢复默认</button>
      <button id="btnApplyParams" class="btn-primary">应用参数并运行回测</button>
    </div>
  </div>

  <!-- Row: Equity + Metrics sidebar -->
  <div class="grid-3" style="margin-bottom: 1.5rem;">
    <div class="panel">
      <div class="panel-header">净值曲线 & 回撤</div>
      <div class="panel-body"><div class="chart" id="chartEquity"></div></div>
    </div>
    <div class="panel">
      <div class="panel-header">风险管理指标</div>
      <div class="panel-body">
        <div class="chart" id="chartRiskGauge" style="height:420px;"></div>
      </div>
    </div>
  </div>

  <!-- Row: Monthly heatmap + Returns distribution -->
  <div class="grid-2">
    <div class="panel">
      <div class="panel-header">月度收益热力图 (%)</div>
      <div class="panel-body"><div class="chart" id="chartMonthly"></div></div>
    </div>
    <div class="panel">
      <div class="panel-header">日收益分布</div>
      <div class="panel-body"><div class="chart" id="chartReturnsDist"></div></div>
    </div>
  </div>

  <!-- Rolling Sharpe -->
  <div class="panel">
    <div class="panel-header">滚动夏普比率 (252日)</div>
    <div class="panel-body"><div class="chart" id="chartRollingSharpe" style="height:300px;"></div></div>
  </div>

  <!-- Trade history -->
  <div class="panel">
    <div class="panel-header">
      交易明细
      <span style="font-weight:400;font-size:0.8rem;color:var(--text-secondary);" id="tradeCount"></span>
    </div>
    <div class="panel-body">
      <div class="trade-table-wrap">
        <table class="trade-table">
          <thead>
            <tr>
              <th>日期</th><th>方向</th><th>标的</th>
              <th>数量(股)</th><th>价格</th><th>金额</th><th>佣金</th>
            </tr>
          </thead>
          <tbody id="tradeBody">
            <tr><td colspan="7" style="text-align:center;padding:2rem;color:#999;">加载中...</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- Strategy comparison -->
  <div class="panel" id="comparePanel">
    <div class="panel-header">
      策略对比
      <div class="compare-header">
        <div id="compareCheckboxes" style="display:flex;gap:0.8rem;flex-wrap:wrap;"></div>
        <button id="btnCompare" style="padding:0.3rem 0.8rem;border-radius:4px;background:#1f77b4;color:#fff;border:none;font-size:0.8rem;cursor:pointer;">运行对比</button>
      </div>
    </div>
    <div class="panel-body">
      <div class="compare-chart" id="chartCompareEquity"></div>
    </div>
    <div class="panel-body">
      <div class="compare-table-wrap">
        <table class="compare-table" id="compareTable">
          <thead id="compareTableHead"></thead>
          <tbody id="compareTableBody"></tbody>
        </table>
      </div>
    </div>
  </div>

</div><!-- /tab-backtest -->

<div id="tab-quotes" class="tab-content" style="display:none;">

  <div class="search-bar">
    <div class="search-input-wrap">
      <input type="text" id="stockSearch" placeholder="输入股票代码或名称，如 000001 或 平安银行 (Ctrl+K)" autocomplete="off">
      <div id="searchDropdown" class="search-dropdown"></div>
    </div>
    <div class="date-shortcuts">
      <button class="date-shortcut" data-period="1m">1月</button>
      <button class="date-shortcut" data-period="3m">3月</button>
      <button class="date-shortcut" data-period="6m">6月</button>
      <button class="date-shortcut active" data-period="1y">1年</button>
      <button class="date-shortcut" data-period="ytd">年初至今</button>
      <button class="date-shortcut" data-period="all">全部</button>
    </div>
    <div class="date-controls">
      <input type="date" id="dateStart" title="开始日期">
      <span class="date-sep">至</span>
      <input type="date" id="dateEnd" title="结束日期">
      <button id="btnRefreshKline" class="btn-refresh">刷新</button>
    </div>
  </div>

  <!-- Market overview -->
  <div class="panel" id="marketOverviewPanel">
    <div class="panel-header">
      <span>市场概览</span>
      <span style="font-weight:400;font-size:0.78rem;color:var(--text-secondary);" id="marketUpdateTime">加载中...</span>
    </div>
    <div class="panel-body" style="padding:0.5rem 1rem;">
      <div id="marketIndices" style="display:flex;gap:1rem;flex-wrap:wrap;margin-bottom:0.5rem;font-size:0.85rem;"></div>
      <div style="overflow-x:auto;">
        <table class="trade-table" style="font-size:0.78rem;">
          <thead>
            <tr><th>代码</th><th>名称</th><th>最新价</th><th>涨跌幅</th><th>成交量</th></tr>
          </thead>
          <tbody id="marketStockList">
            <tr><td colspan="5" style="text-align:center;color:#999;">加载中...</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="watchlist-panel" id="watchlistPanel">
    <div class="watchlist-header">
      <span>&#9733; 自选股</span>
      <span class="watchlist-count" id="watchlistCount">0只</span>
    </div>
    <div class="watchlist-items" id="watchlistItems">
      <div class="watchlist-empty">搜索股票并点击 <b>&#9734;</b> 添加到自选</div>
    </div>
  </div>

  <div class="panel">
    <div class="panel-header">
      <span id="klineTitle">K线图 — 请选择股票</span>
      <span id="klineLoading" style="display:none;color:var(--text-secondary);font-size:0.85rem;">加载中...</span>
    </div>
    <div class="panel-body">
      <div class="chart" id="chartKline" style="height:800px;"></div>
    </div>
  </div>

  <div id="klineError" class="error-state" style="display:none;"></div>

</div><!-- /tab-quotes -->

</div>

<script>
// ── Helpers ────────────────────────────────────────────────────
const $ = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);

async function fetchJSON(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} from ${url}`);
  return resp.json();
}

function fmtMoney(v) {
  if (v == null) return '--';
  return '¥' + v.toLocaleString('zh-CN', {minimumFractionDigits: 0, maximumFractionDigits: 0});
}
function fmtPct(v, digits=2) {
  if (v == null) return '--';
  const p = (v * 100).toFixed(digits);
  return (v >= 0 ? '+' : '') + p + '%';
}
function clsPct(v) {
  if (v == null) return 'neutral';
  return v >= 0 ? 'positive' : 'negative';
}

function initChart(domId) {
  const el = document.getElementById(domId);
  const chart = echarts.init(el);
  // Resize handler
  new ResizeObserver(() => chart.resize()).observe(el);
  window.addEventListener('resize', () => chart.resize());
  return chart;
}

// ── Init charts ────────────────────────────────────────────────
const chartEquity = initChart('chartEquity');
const chartMonthly = initChart('chartMonthly');
const chartReturnsDist = initChart('chartReturnsDist');
const chartRollingSharpe = initChart('chartRollingSharpe');
const chartRiskGauge = initChart('chartRiskGauge');
let klineChart = null;
let _currentKlineStock = null;

// ── Render functions ───────────────────────────────────────────

function renderMetrics(m) {
  $('#mTotalReturn').textContent = fmtPct(m.total_return);
  $('#mTotalReturn').className = 'metric-value ' + clsPct(m.total_return);
  $('#mAnnReturn').textContent = fmtPct(m.annualized_return);
  $('#mAnnReturn').className = 'metric-value ' + clsPct(m.annualized_return);
  $('#mSharpe').textContent = (m.sharpe_ratio || 0).toFixed(2);
  $('#mMaxDD').textContent = fmtPct(m.max_drawdown);
  $('#mWinRate').textContent = fmtPct(m.win_rate, 1);
  $('#mProfitFactor').textContent = (m.profit_factor === null || !isFinite(m.profit_factor)) ? '∞' : (m.profit_factor || 0).toFixed(2);
  $('#mTotalTrades').textContent = m.total_trades || 0;
  $('#mFinalNav').textContent = fmtMoney(m.final_nav);
  // Data source badge
  const badge = $('#dataSourceBadge');
  if (m.data_source === 'real') {
    badge.textContent = 'AKShare 真实数据';
    badge.style.background = 'rgba(25,135,84,0.25)';
  } else {
    badge.textContent = '模拟数据';
    badge.style.background = 'rgba(255,255,255,0.15)';
  }
  // Update header info
  if (m.strategy_name) {
    $('#strategyLabel').textContent = m.strategy_name;
  }
  if (m.period_start) {
    $('#periodSpan').textContent = m.period_start + ' ~ ' + m.period_end;
  }
  if (m.strategy_id && $('#strategySelect').value !== m.strategy_id) {
    $('#strategySelect').value = m.strategy_id;
  }
}

function renderEquity(data) {
  chartEquity.setOption({
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'cross', crossStyle: { color: '#999' } },
      formatter: function(params) {
        const d = params[0];
        return `<b>${d.axisValue}</b><br/>
          净值: ¥${d.value.toLocaleString('zh-CN', {minimumFractionDigits: 0, maximumFractionDigits: 0})}`;
      }
    },
    legend: { data: ['净值', '回撤'], bottom: 0 },
    grid: { left: '3%', right: '4%', bottom: '12%', top: '8%' },
    xAxis: {
      type: 'category', data: data.dates, boundaryGap: false,
      axisLabel: { formatter: v => v.slice(0, 7) }
    },
    yAxis: [
      {
        type: 'value', name: '净值 (¥)',
        axisLabel: { formatter: v => (v/10000).toFixed(0) + '万' }
      },
      {
        type: 'value', name: '回撤',
        axisLabel: { formatter: v => (v*100).toFixed(0) + '%' },
      }
    ],
    series: [
      {
        name: '净值', type: 'line', data: data.nav,
        smooth: false, lineStyle: { width: 1.5, color: '#1f77b4' },
        areaStyle: { color: 'rgba(31,119,180,0.08)' },
        showSymbol: false,
      },
      {
        name: '回撤', type: 'line', data: data.drawdown, yAxisIndex: 1,
        smooth: false, lineStyle: { width: 0.8, color: '#dc3545' },
        areaStyle: { color: 'rgba(220,53,69,0.15)' },
        showSymbol: false,
      }
    ]
  });
}

function renderRiskGauge(m) {
  chartRiskGauge.setOption({
    tooltip: { trigger: 'item' },
    grid: { left: '5%', right: '10%', bottom: '5%', top: '8%' },
    series: [
      {
        type: 'gauge', center: ['25%', '55%'], radius: '50%',
        startAngle: 210, endAngle: -30,
        min: -1, max: 1,
        detail: { formatter: '{value}', fontSize: 13, offsetCenter: [0, '55%'] },
        data: [{ value: m.max_drawdown != null ? parseFloat(m.max_drawdown.toFixed(3)) : 0, name: '最大回撤' }],
        axisLine: { lineStyle: { width: 12,
          color: [[0.3, '#dc3545'], [0.6, '#ff7f0e'], [1, '#198754']] } },
        pointer: { length: '70%', width: 4 },
        axisTick: { show: false },
        splitLine: { show: false },
        axisLabel: { show: false },
      },
      {
        type: 'gauge', center: ['75%', '55%'], radius: '50%',
        startAngle: 210, endAngle: -30,
        min: -2, max: 4,
        detail: { formatter: '{value}', fontSize: 13, offsetCenter: [0, '55%'] },
        data: [{ value: m.sharpe_ratio != null ? parseFloat(Math.min(m.sharpe_ratio, 4).toFixed(2)) : 0, name: '夏普比率' }],
        axisLine: { lineStyle: { width: 12,
          color: [[0.3, '#dc3545'], [0.5, '#ff7f0e'], [0.7, '#1f77b4'], [1, '#198754']] } },
        pointer: { length: '70%', width: 4 },
        axisTick: { show: false },
        splitLine: { show: false },
        axisLabel: { show: false },
      }
    ],
    graphic: [
      { type: 'text', left: '17%', bottom: 10, style: { text: '回撤', fontSize: 11, fill: '#666' } },
      { type: 'text', left: '74%', bottom: 10, style: { text: '夏普', fontSize: 11, fill: '#666' } },
    ]
  });
}

function renderMonthly(data) {
  if (!data.years.length) {
    chartMonthly.setOption({ title: { text: '暂无数据', left: 'center', top: 'center' } });
    return;
  }
  const monthLabels = ['', 'Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  const xLabels = data.months.map(m => monthLabels[m] || m + '月');
  chartMonthly.setOption({
    tooltip: {
      formatter: function(p) {
        return `${data.years[p.value[0]]}年 ${data.months[p.value[1]]}月<br/>收益: <b>${p.value[2]}%</b>`;
      }
    },
    grid: { left: '8%', right: '5%', bottom: '8%', top: '5%' },
    xAxis: {
      type: 'category', data: xLabels, axisLabel: { fontSize: 10 },
      splitArea: { show: true }
    },
    yAxis: {
      type: 'category', data: data.years,
      axisLabel: { fontSize: 10 },
    },
    visualMap: {
      min: -15, max: 15,
      calculable: true,
      orient: 'horizontal',
      left: 'center',
      bottom: 0,
      inRange: { color: ['#dc3545', '#f8d7da', '#f8f9fa', '#d4edda', '#198754'] },
      textStyle: { color: '#666', fontSize: 10 }
    },
    series: [{
      type: 'heatmap',
      data: data.data,
      label: { show: true, fontSize: 9,
        formatter: p => p.value[2] != null ? p.value[2].toFixed(1) : '' },
      emphasis: { itemStyle: { shadowBlur: 10, shadowColor: 'rgba(0,0,0,0.25)' } }
    }]
  });
}

function renderReturnsDist(data) {
  if (!data.length) {
    chartReturnsDist.setOption({ title: { text: '暂无数据', left: 'center', top: 'center' } });
    return;
  }
  chartReturnsDist.setOption({
    tooltip: { trigger: 'axis' },
    grid: { left: '3%', right: '4%', bottom: '8%', top: '8%' },
    xAxis: {
      name: '日收益 (%)',
      axisLabel: { formatter: v => v + '%' }
    },
    yAxis: { name: '频次' },
    series: [{
      type: 'histogram',
      data: data,
      barWidth: '99%',
      itemStyle: {
        color: function(params) {
          return params.value[0] >= 0 ? '#198754' : '#dc3545';
        }
      }
    }]
  });
}

function renderRollingSharpe(data) {
  if (!data.dates.length) {
    chartRollingSharpe.setOption({ title: { text: '暂无数据', left: 'center', top: 'center' } });
    return;
  }
  chartRollingSharpe.setOption({
    tooltip: { trigger: 'axis' },
    grid: { left: '3%', right: '4%', bottom: '8%', top: '8%' },
    xAxis: { type: 'category', data: data.dates, boundaryGap: false },
    yAxis: {
      name: 'Sharpe',
      axisLabel: { formatter: v => v.toFixed(1) }
    },
    series: [{
      type: 'line', data: data.values,
      smooth: true, lineStyle: { width: 1.5, color: '#ff7f0e' },
      showSymbol: false,
      markLine: {
        silent: true,
        data: [{ yAxis: 0, lineStyle: { color: '#aaa', type: 'dashed' } }]
      }
    }]
  });
}

let _stockNames = {};

function renderTrades(trades) {
  const tbody = $('#tradeBody');
  $('#tradeCount').textContent = `(${trades.length} 笔)`;
  if (!trades.length) {
    tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;padding:2rem;color:#999;">无交易记录</td></tr>';
    return;
  }
  tbody.innerHTML = trades.map(t => {
    const badge = t.direction === 'BUY'
      ? '<span class="badge badge-buy">买入</span>'
      : '<span class="badge badge-sell">卖出</span>';
    const displayName = _stockNames[t.symbol] || t.symbol;
    return `<tr>
      <td>${t.timestamp.slice(0, 10)}</td>
      <td>${badge}</td>
      <td title="${t.symbol}">${displayName}</td>
      <td class="number">${t.quantity.toLocaleString()}</td>
      <td class="number">¥${t.price.toFixed(2)}</td>
      <td class="number">¥${t.turnover.toLocaleString('zh-CN', {maximumFractionDigits: 0})}</td>
      <td class="number">¥${t.commission.toFixed(2)}</td>
    </tr>`;
  }).join('');
}

// ── Strategy switching ─────────────────────────────────────────

let _strategiesCache = [];

async function initStrategySelector() {
  try {
    _strategiesCache = await fetchJSON('/api/strategies');
    const select = $('#strategySelect');
    select.innerHTML = _strategiesCache.map(s =>
      `<option value="${s.id}">${s.display_name}</option>`
    ).join('');
    const summary = await fetchJSON('/api/summary');
    if (summary.strategy_id) {
      select.value = summary.strategy_id;
    }
    // Build compare checkboxes after strategies loaded
    buildCompareCheckboxes();
  } catch (err) {
    console.error('Failed to load strategies:', err);
  }
}

// Rebuild params panel when strategy changes
$('#strategySelect').addEventListener('change', function() {
  var sid = this.value;
  if ($('#paramsPanel').style.display !== 'none') {
    openParamsPanel(sid);
  }
});

// ── Parameter panel ─────────────────────────────────────────────

$('#btnCloseParams').addEventListener('click', function() {
  $('#paramsPanel').style.display = 'none';
});

// Add "参数" button to header after strategy select
(function() {
  var btn = document.createElement('button');
  btn.id = 'btnOpenParams';
  btn.textContent = '参数';
  btn.style.cssText = 'padding:0.3rem 0.6rem;border-radius:4px;border:1px solid rgba(255,255,255,0.3);background:rgba(255,255,255,0.1);color:#fff;font-size:0.82rem;cursor:pointer;';
  btn.addEventListener('click', function() {
    var panel = $('#paramsPanel');
    if (panel.style.display === 'none') {
      openParamsPanel($('#strategySelect').value);
      panel.style.display = 'block';
      panel.scrollIntoView({ behavior: 'smooth' });
    } else {
      panel.style.display = 'none';
    }
  });
  $('#strategySelect').insertAdjacentElement('afterend', btn);
})();

function openParamsPanel(strategyId) {
  var info = _strategiesCache.find(function(s) { return s.id === strategyId; });
  if (!info) return;
  $('#paramsStrategyName').textContent = info.display_name + ' 参数配置';
  var meta = info.param_meta || {};
  var defaults = info.default_params || {};

  var html = '';
  Object.keys(defaults).forEach(function(key) {
    var m = meta[key] || {};
    var label = m.label || key;
    var type = m.type || typeof defaults[key];
    var val = defaults[key];
    var showIf = m.show_if;

    // Determine if this field should be shown (show_if support)
    var hiddenClass = '';
    if (showIf) {
      var showKey = Object.keys(showIf)[0];
      var showVal = showIf[showKey];
      if (defaults[showKey] !== showVal) hiddenClass = ' cond-hidden';
    }

    var inputHtml = '';
    if (type === 'bool') {
      inputHtml = '<div class="checkbox-row">' +
        '<input type="checkbox" id="param_' + key + '" ' + (val ? 'checked' : '') + ' data-key="' + key + '" data-type="bool">' +
        '<label for="param_' + key + '">' + label + '</label></div>';
    } else if (type === 'pct') {
      var pctVal = (val * 100).toFixed(1);
      inputHtml = '<input type="number" id="param_' + key + '" class="pct-input" value="' + pctVal +
        '" data-key="' + key + '" data-type="pct" step="0.1" min="' + ((m.min || 0) * 100) + '" max="' + ((m.max || 1) * 100) + '">' +
        '<span style="font-size:0.7rem;color:var(--text-secondary);">当前: ' + (val*100).toFixed(1) + '%</span>';
    } else if (type === 'int') {
      inputHtml = '<input type="number" id="param_' + key + '" value="' + val +
        '" data-key="' + key + '" data-type="int" step="1" min="' + (m.min || 1) + '" max="' + (m.max || 1000) + '">';
    } else {
      // float or string
      inputHtml = '<input type="' + (type === 'float' ? 'number' : 'text') + '" id="param_' + key + '" value="' + val +
        '" data-key="' + key + '" data-type="' + type + '"' + (type === 'float' ? ' step="0.1"' : '') + '>';
    }

    html += '<div class="param-field' + hiddenClass + '" id="pf_' + key + '"><label>' + label + '</label>' + inputHtml + '</div>';
  });

  $('#paramsBody').innerHTML = html || '<div style="color:var(--text-secondary);">此策略无可配置参数</div>';

  // Handle checkbox show_if changes
  $('#paramsBody').querySelectorAll('input[type="checkbox"]').forEach(function(cb) {
    cb.addEventListener('change', function() {
      var key = this.getAttribute('data-key');
      // Find fields that depend on this key
      Object.keys(meta).forEach(function(k) {
        var m = meta[k];
        if (m.show_if && m.show_if[key] !== undefined) {
          var fieldEl = $('#pf_' + k);
          if (fieldEl) {
            var showWhen = m.show_if[key];
            if (showWhen === true) {
              fieldEl.classList.toggle('cond-hidden', !cb.checked);
            }
          }
        }
      });
    });
  });
}

function collectParams() {
  var params = {};
  $('#paramsBody').querySelectorAll('input').forEach(function(inp) {
    var key = inp.getAttribute('data-key');
    var type = inp.getAttribute('data-type');
    if (type === 'bool') {
      params[key] = inp.checked;
    } else if (type === 'pct') {
      params[key] = parseFloat(inp.value) / 100;
    } else if (type === 'int') {
      params[key] = parseInt(inp.value) || 0;
    } else if (type === 'float') {
      params[key] = parseFloat(inp.value) || 0;
    } else {
      params[key] = inp.value;
    }
  });
  return params;
}

$('#btnResetParams').addEventListener('click', function() {
  openParamsPanel($('#strategySelect').value);
});

$('#btnApplyParams').addEventListener('click', async function() {
  var strategyId = $('#strategySelect').value;
  if (!strategyId) return;

  var overlay = $('#loadingOverlay');
  overlay.classList.add('active');
  $('#btnApplyParams').disabled = true;

  try {
    var customParams = collectParams();
    const resp = await fetch('/api/backtest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ strategy_id: strategyId, params: customParams }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Backtest failed');
    await loadAll();
  } catch (err) {
    alert('回测失败: ' + err.message);
  } finally {
    overlay.classList.remove('active');
    $('#btnApplyParams').disabled = false;
  }
});

$('#btnRunBacktest').addEventListener('click', async function() {
  const strategyId = $('#strategySelect').value;
  if (!strategyId) return;

  const overlay = $('#loadingOverlay');
  overlay.classList.add('active');
  $('#btnRunBacktest').disabled = true;

  try {
    var customParams = null;
    if ($('#paramsPanel').style.display !== 'none') {
      customParams = collectParams();
    }
    const resp = await fetch('/api/backtest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ strategy_id: strategyId, params: customParams || undefined }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Backtest failed');
    await loadAll();
  } catch (err) {
    alert('回测失败: ' + err.message);
  } finally {
    overlay.classList.remove('active');
    $('#btnRunBacktest').disabled = false;
  }
});

// ── Strategy comparison ─────────────────────────────────────────

let chartCompareEquity = null;
let _compareLoaded = false;

function buildCompareCheckboxes() {
  var container = $('#compareCheckboxes');
  container.innerHTML = _strategiesCache.map(function(s) {
    return '<label class="compare-checkbox-label">' +
      '<input type="checkbox" value="' + s.id + '" ' + (s.id === 'ashare_swing' ? 'checked' : '') + '>' +
      s.display_name + '</label>';
  }).join('');
}

function initCompareChart() {
  if (chartCompareEquity) { chartCompareEquity.resize(); return; }
  var el = $('#chartCompareEquity');
  chartCompareEquity = echarts.init(el);
  new ResizeObserver(function() { chartCompareEquity.resize(); }).observe(el);
  window.addEventListener('resize', function() { chartCompareEquity.resize(); });
}

$('#btnCompare').addEventListener('click', async function() {
  var checks = document.querySelectorAll('#compareCheckboxes input[type="checkbox"]:checked');
  var ids = Array.from(checks).map(function(c) { return c.value; });
  if (!ids.length) { alert('请选择至少一个策略进行对比'); return; }

  $('#btnCompare').disabled = true;
  $('#btnCompare').textContent = '运行中...';

  try {
    var resp = await fetch('/api/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ strategy_ids: ids }),
    });
    var data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Compare failed');
    renderCompare(data.strategies);
  } catch (err) {
    alert('对比失败: ' + err.message);
  } finally {
    $('#btnCompare').disabled = false;
    $('#btnCompare').textContent = '运行对比';
  }
});

var COMPARE_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2'];

function renderCompare(strategies) {
  initCompareChart();

  var sids = Object.keys(strategies);
  if (!sids.length) return;

  // Build equity overlay chart
  var seriesList = [];
  var legendData = [];
  var allDates = [];

  sids.forEach(function(sid, idx) {
    var s = strategies[sid];
    var dates = s.equity.dates;
    var nav = s.equity.nav;
    if (dates.length > allDates.length) allDates = dates;
    seriesList.push({
      name: s.name,
      type: 'line',
      data: nav,
      smooth: false,
      showSymbol: false,
      lineStyle: { width: 1.5, color: COMPARE_COLORS[idx % COMPARE_COLORS.length] },
    });
    legendData.push(s.name);
  });

  chartCompareEquity.setOption({
    tooltip: { trigger: 'axis' },
    legend: { data: legendData, bottom: 0, textStyle: { fontSize: 10 } },
    grid: { left: '3%', right: '4%', bottom: '12%', top: '5%' },
    xAxis: {
      type: 'category', data: allDates, boundaryGap: false,
      axisLabel: { formatter: function(v) { return v.slice(0, 7); } }
    },
    yAxis: {
      type: 'value', name: '净值 (¥)',
      axisLabel: { formatter: function(v) { return (v/10000).toFixed(0) + '万'; } }
    },
    series: seriesList,
  }, { notMerge: true });

  // Build comparison table
  var metrics = [
    { key: 'total_return', label: '总收益', fmt: 'pct' },
    { key: 'annualized_return', label: '年化收益', fmt: 'pct' },
    { key: 'sharpe_ratio', label: '夏普比率', fmt: 'num2' },
    { key: 'sortino_ratio', label: '索提诺比率', fmt: 'num2' },
    { key: 'max_drawdown', label: '最大回撤', fmt: 'pct' },
    { key: 'calmar_ratio', label: '卡尔玛比率', fmt: 'num2' },
    { key: 'win_rate', label: '胜率', fmt: 'pct' },
    { key: 'profit_factor', label: '盈亏比', fmt: 'num2' },
    { key: 'total_trades', label: '交易笔数', fmt: 'int' },
    { key: 'annualized_volatility', label: '年化波动', fmt: 'pct' },
  ];

  // Collect values for best/worst detection
  var valMatrix = {};
  metrics.forEach(function(m) {
    valMatrix[m.key] = sids.map(function(sid) {
      var v = strategies[sid].metrics[m.key];
      if (m.key === 'total_trades') v = strategies[sid].total_trades;
      return v != null ? v : null;
    });
  });

  function isBest(key, val) {
    var vals = valMatrix[key].filter(function(v) { return v != null; });
    if (!vals.length) return false;
    if (key === 'max_drawdown' || key === 'annualized_volatility') {
      return val === Math.max(...vals); // less negative = best
    }
    return val === Math.max(...vals);
  }

  function isWorst(key, val) {
    var vals = valMatrix[key].filter(function(v) { return v != null; });
    if (!vals.length) return false;
    if (key === 'max_drawdown' || key === 'annualized_volatility') {
      return val === Math.min(...vals);
    }
    return val === Math.min(...vals);
  }

  // Build table header
  var headHtml = '<tr><th>指标</th>' + sids.map(function(sid) {
    return '<th>' + strategies[sid].name + '</th>';
  }).join('') + '</tr>';
  $('#compareTableHead').innerHTML = headHtml;

  // Build table body
  var bodyHtml = metrics.map(function(m) {
    return '<tr>' +
      '<td>' + m.label + '</td>' +
      sids.map(function(sid) {
        var v = strategies[sid].metrics[m.key];
        if (m.key === 'total_trades') v = strategies[sid].total_trades;
        var display = '--';
        if (v != null) {
          if (m.fmt === 'pct') display = (v * 100).toFixed(2) + '%';
          else if (m.fmt === 'num2') display = v.toFixed(2);
          else if (m.fmt === 'int') display = v;
          else display = v;
        }
        var cls = '';
        if (isBest(m.key, v)) cls = 'best';
        else if (isWorst(m.key, v)) cls = 'worst';
        return '<td class="' + cls + '">' + display + '</td>';
      }).join('') +
    '</tr>';
  }).join('');
  $('#compareTableBody').innerHTML = bodyHtml;
}

// ── Load all data ──────────────────────────────────────────────

async function loadAll() {
  try {
    const [summary, equity, monthly, trades, dailyRets, rollingSharpe, stocks] = await Promise.all([
      fetchJSON('/api/summary'),
      fetchJSON('/api/equity'),
      fetchJSON('/api/monthly'),
      fetchJSON('/api/trades'),
      fetchJSON('/api/daily_returns'),
      fetchJSON('/api/rolling_sharpe'),
      fetchJSON('/api/stocks'),
    ]);
    _stockNames = stocks;

    renderMetrics(summary);
    renderEquity(equity);
    renderRiskGauge(summary);
    renderMonthly(monthly);
    renderReturnsDist(dailyRets);
    renderRollingSharpe(rollingSharpe);
    renderTrades(trades);
  } catch (err) {
    console.error(err);
    document.querySelector('.container').insertAdjacentHTML('afterbegin',
      `<div class="error-state">数据加载失败: ${err.message}<br>
      请确保后端已启动 (py -3.12 web_app.py)</div>`);
  }
}

// ── Technical indicators (client-side) ─────────────────────────

function calcSMA(data, period) {
  const result = new Array(data.length).fill(null);
  let sum = 0;
  for (let i = 0; i < data.length; i++) {
    sum += data[i];
    if (i >= period - 1) {
      if (i >= period) sum -= data[i - period];
      result[i] = sum / period;
    }
  }
  return result;
}

function calcEMA(data, period) {
  const result = new Array(data.length).fill(null);
  let start = -1;
  for (let i = 0; i < data.length; i++) {
    if (data[i] != null) { start = i; break; }
  }
  if (start < 0) return result;
  // Init with SMA
  let sum = 0, count = 0;
  for (let i = start; i < start + period && i < data.length; i++) {
    if (data[i] != null) { sum += data[i]; count++; }
  }
  if (count === 0) return result;
  const k = 2 / (period + 1);
  let ema = sum / count;
  result[start + period - 1] = ema;
  for (let i = start + period; i < data.length; i++) {
    if (data[i] != null) {
      ema = (data[i] - ema) * k + ema;
    }
    result[i] = ema;
  }
  return result;
}

function calcMACD(closes, fast, slow, signal) {
  fast = fast || 12; slow = slow || 26; signal = signal || 9;
  const emaFast = calcEMA(closes, fast);
  const emaSlow = calcEMA(closes, slow);
  const dif = new Array(closes.length).fill(null);
  for (let i = 0; i < closes.length; i++) {
    if (emaFast[i] != null && emaSlow[i] != null) {
      dif[i] = emaFast[i] - emaSlow[i];
    }
  }
  const dea = calcEMA(dif, signal);
  const histogram = new Array(closes.length).fill(null);
  for (let i = 0; i < closes.length; i++) {
    if (dif[i] != null && dea[i] != null) {
      histogram[i] = (dif[i] - dea[i]) * 2;  // ×2 for visibility, matching Chinese convention
    }
  }
  return { dif, dea, histogram };
}

function calcRSI(closes, period) {
  period = period || 14;
  const result = new Array(closes.length).fill(null);
  if (closes.length <= period) return result;
  let avgGain = 0, avgLoss = 0;
  for (let i = 1; i <= period; i++) {
    const delta = closes[i] - closes[i - 1];
    if (delta > 0) avgGain += delta;
    else avgLoss -= delta;
  }
  avgGain /= period; avgLoss /= period;
  if (avgLoss === 0) result[period] = 100;
  else result[period] = 100 - (100 / (1 + avgGain / avgLoss));
  for (let i = period + 1; i < closes.length; i++) {
    const delta = closes[i] - closes[i - 1];
    const gain = delta > 0 ? delta : 0;
    const loss = delta < 0 ? -delta : 0;
    avgGain = (avgGain * (period - 1) + gain) / period;
    avgLoss = (avgLoss * (period - 1) + loss) / period;
    if (avgLoss === 0) result[i] = 100;
    else result[i] = 100 - (100 / (1 + avgGain / avgLoss));
  }
  return result;
}

function calcKDJ(highs, lows, closes, period, signal) {
  period = period || 9; signal = signal || 3;
  const n = closes.length;
  const kArr = new Array(n).fill(null);
  const dArr = new Array(n).fill(null);
  const jArr = new Array(n).fill(null);
  if (n < period) return { k: kArr, d: dArr, j: jArr };

  const rsv = new Array(n).fill(null);
  for (let i = period - 1; i < n; i++) {
    let h = highs[i], l = lows[i];
    for (let j = i - period + 1; j < i; j++) {
      if (highs[j] > h) h = highs[j];
      if (lows[j] < l) l = lows[j];
    }
    if (h !== l) rsv[i] = (closes[i] - l) / (h - l) * 100;
    else rsv[i] = 50;
  }

  const start = period - 1;
  kArr[start] = 50; dArr[start] = 50; jArr[start] = 50;
  const ak = 1 / signal;
  for (let i = start + 1; i < n; i++) {
    if (rsv[i] != null) {
      kArr[i] = ak * rsv[i] + (1 - ak) * kArr[i - 1];
    } else {
      kArr[i] = kArr[i - 1];
    }
    dArr[i] = ak * kArr[i] + (1 - ak) * dArr[i - 1];
    jArr[i] = 3 * kArr[i] - 2 * dArr[i];
  }
  return { k: kArr, d: dArr, j: jArr };
}

function calcBOLL(closes, period, nStd) {
  period = period || 20; nStd = nStd || 2;
  const middle = calcSMA(closes, period);
  const upper = new Array(closes.length).fill(null);
  const lower = new Array(closes.length).fill(null);
  for (let i = period - 1; i < closes.length; i++) {
    let sum = 0;
    for (let j = i - period + 1; j <= i; j++) sum += closes[j];
    const mean = sum / period;
    let variance = 0;
    for (let j = i - period + 1; j <= i; j++) variance += (closes[j] - mean) * (closes[j] - mean);
    const std = Math.sqrt(variance / period);
    upper[i] = middle[i] + nStd * std;
    lower[i] = middle[i] - nStd * std;
  }
  return { middle, upper, lower };
}

// ── Tab switching ───────────────────────────────────────────────

(function() {
  document.querySelectorAll('.tab-btn').forEach(function(btn) {
    btn.addEventListener('click', function() {
      var tabId = this.getAttribute('data-tab');
      document.querySelectorAll('.tab-btn').forEach(function(b) { b.classList.remove('active'); });
      this.classList.add('active');
      document.querySelectorAll('.tab-content').forEach(function(tc) { tc.classList.remove('active'); });
      document.getElementById('tab-' + tabId).classList.add('active');
      if (tabId === 'backtest') {
        [chartEquity, chartMonthly, chartReturnsDist, chartRollingSharpe, chartRiskGauge].forEach(function(c) { c.resize(); });
      } else if (tabId === 'quotes') {
        initKlineChart();
        loadMarketOverview();
      }
    });
  });
})();

// ── Stock search autocomplete ───────────────────────────────────

var _searchTimer = null;
var _searchSelectedIndex = -1;

$('#stockSearch').addEventListener('input', function() {
  var q = this.value.trim();
  clearTimeout(_searchTimer);
  _searchSelectedIndex = -1;
  if (q.length < 1) {
    $('#searchDropdown').classList.remove('active');
    return;
  }
  _searchTimer = setTimeout(function() {
    fetchJSON('/api/stock/search?q=' + encodeURIComponent(q)).then(function(results) {
      var dd = $('#searchDropdown');
      if (!results || !results.length) {
        dd.innerHTML = '<div class="search-dropdown-item" style="color:#999;">未找到匹配股票</div>';
        dd.classList.add('active');
        return;
      }
      dd.innerHTML = results.map(function(s, i) {
        var watched = isWatched(s.symbol) ? ' watched' : '';
        var star = isWatched(s.symbol) ? '&#9733;' : '&#9734;';
        return '<div class="search-dropdown-item" data-index="' + i + '" data-code="' + s.symbol + '" data-name="' + s.name + '">' +
          '<span class="star-btn' + watched + '" data-code="' + s.symbol + '" data-name="' + s.name + '" title="添加/移除自选">' + star + '</span>' +
          '<span class="stock-code">' + s.symbol + '</span>' +
          '<span class="stock-name">' + s.name + '</span>' +
          '<span class="stock-exchange">' + s.exchange + '</span>' +
        '</div>';
      }).join('');
      dd.classList.add('active');
    }).catch(function() {});
  }, 300);
});

$('#stockSearch').addEventListener('keydown', function(e) {
  var dd = $('#searchDropdown');
  var items = dd.querySelectorAll('.search-dropdown-item[data-code]');
  if (!items.length) return;
  if (e.key === 'ArrowDown') {
    e.preventDefault();
    _searchSelectedIndex = Math.min(_searchSelectedIndex + 1, items.length - 1);
    updateDropdownHighlight(items);
  } else if (e.key === 'ArrowUp') {
    e.preventDefault();
    _searchSelectedIndex = Math.max(_searchSelectedIndex - 1, 0);
    updateDropdownHighlight(items);
  } else if (e.key === 'Enter') {
    e.preventDefault();
    if (_searchSelectedIndex >= 0 && _searchSelectedIndex < items.length) {
      var item = items[_searchSelectedIndex];
      selectStock(item.getAttribute('data-code'), item.getAttribute('data-name'));
    }
  } else if (e.key === 'Escape') {
    dd.classList.remove('active');
    _searchSelectedIndex = -1;
  }
});

function updateDropdownHighlight(items) {
  items.forEach(function(item, i) {
    item.style.background = i === _searchSelectedIndex ? '#f0f5ff' : '';
  });
}

$('#searchDropdown').addEventListener('click', function(e) {
  var starBtn = e.target.closest('.star-btn');
  if (starBtn) {
    e.stopPropagation();
    var code = starBtn.getAttribute('data-code');
    var name = starBtn.getAttribute('data-name');
    toggleWatchlist(code, name);
    return;
  }
  var item = e.target.closest('.search-dropdown-item[data-code]');
  if (item) {
    selectStock(item.getAttribute('data-code'), item.getAttribute('data-name'));
  }
});

document.addEventListener('click', function(e) {
  if (!e.target.closest('.search-input-wrap')) {
    $('#searchDropdown').classList.remove('active');
    _searchSelectedIndex = -1;
  }
});

function selectStock(code, name) {
  $('#stockSearch').value = code + ' ' + name;
  $('#searchDropdown').classList.remove('active');
  _searchSelectedIndex = -1;
  _currentKlineStock = { code: code, name: name };
  updateDateShortcuts('1y');
  loadKlineData(code, name);
}

// ── K-line chart ────────────────────────────────────────────────

function initKlineChart() {
  if (klineChart) { klineChart.resize(); return; }
  var el = document.getElementById('chartKline');
  if (!el || el.offsetParent === null) return; // not visible yet
  klineChart = echarts.init(el);
  new ResizeObserver(function() { klineChart.resize(); }).observe(el);
  window.addEventListener('resize', function() { klineChart.resize(); });
  showKlinePlaceholder();
}

function showKlinePlaceholder() {
  if (!klineChart) return;
  klineChart.setOption({
    title: { text: '请选择股票查看K线图', left: 'center', top: 'center',
      textStyle: { color: '#999', fontSize: 14 } }
  }, { notMerge: true });
}

function loadKlineData(code, name) {
  $('#klineLoading').style.display = 'inline';
  $('#klineError').style.display = 'none';
  $('#btnRefreshKline').disabled = true;
  initKlineChart();

  var ds = $('#dateStart').value;
  var de = $('#dateEnd').value;
  var url = '/api/stock/' + encodeURIComponent(code) + '/kline';
  if (ds) url += '?start=' + ds;
  if (de) url += (ds ? '&end=' : '?end=') + de;

  fetchJSON(url).then(function(data) {
    $('#klineLoading').style.display = 'none';
    $('#btnRefreshKline').disabled = false;
    if (data.error && data.empty) {
      if (klineChart) klineChart.setOption({
        title: { text: '该股票暂无数据', left: 'center', top: 'center',
          textStyle: { color: '#999', fontSize: 14 } }
      }, { notMerge: true });
      $('#klineTitle').textContent = name + ' (' + code + ') — 暂无数据';
      return;
    }
    if (data.error) {
      $('#klineError').textContent = data.error;
      $('#klineError').style.display = 'block';
      $('#klineTitle').textContent = 'K线图 — 加载失败';
      return;
    }
    $('#klineTitle').textContent = name + ' (' + code + ') K线图';
    renderKline(data);
  }).catch(function(err) {
    $('#klineLoading').style.display = 'none';
    $('#btnRefreshKline').disabled = false;
    $('#klineError').textContent = '数据加载失败: ' + err.message;
    $('#klineError').style.display = 'block';
  });
}

function renderKline(data) {
  if (!klineChart) return;
  var dates = data.dates;
  var ohlc = data.ohlc;
  var volumes = data.volumes;
  var closes = ohlc.map(function(d) { return d[1]; });
  var highs = ohlc.map(function(d) { return d[3]; });
  var lows = ohlc.map(function(d) { return d[2]; });

  // Compute indicators
  var ma5 = calcSMA(closes, 5);
  var ma10 = calcSMA(closes, 10);
  var ma20 = calcSMA(closes, 20);
  var ma60 = calcSMA(closes, 60);
  var macd = calcMACD(closes, 12, 26, 9);
  var boll = calcBOLL(closes, 20, 2);
  var kdj = calcKDJ(highs, lows, closes, 9, 3);
  var rsi = calcRSI(closes, 14);

  klineChart.setOption({
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'cross' },
      formatter: function(params) {
        var d = params.find(function(p) { return p.seriesName === 'K线'; });
        if (!d) return '';
        var v = d.data;
        if (!v || v.length < 4) return '';
        var i = d.dataIndex;
        var html = '<b>' + d.axisValue + '</b><br/>' +
          '开: ' + v[1].toFixed(2) + ' | 收: ' + v[2].toFixed(2) + '<br/>' +
          '高: ' + v[4].toFixed(2) + ' | 低: ' + v[3].toFixed(2) + '<br/>' +
          'MA5: ' + (ma5[i] != null ? ma5[i].toFixed(2) : '--') +
          ' MA10: ' + (ma10[i] != null ? ma10[i].toFixed(2) : '--') + '<br/>' +
          'MA20: ' + (ma20[i] != null ? ma20[i].toFixed(2) : '--') +
          ' MA60: ' + (ma60[i] != null ? ma60[i].toFixed(2) : '--');
        if (boll.upper[i] != null) {
          html += '<br/><span style="color:#26a69a;">BOLL上: ' + boll.upper[i].toFixed(2) +
                  ' 中: ' + boll.middle[i].toFixed(2) +
                  ' 下: ' + boll.lower[i].toFixed(2) + '</span>';
        }
        if (kdj.k[i] != null) {
          html += '<br/><span style="color:#f5a623;">KDJ: K=' + kdj.k[i].toFixed(1) +
                  ' D=' + kdj.d[i].toFixed(1) + ' J=' + kdj.j[i].toFixed(1) + '</span>';
        }
        if (rsi[i] != null) {
          html += ' <span style="color:#ff7f0e;">RSI=' + rsi[i].toFixed(1) + '</span>';
        }
        return html;
      }
    },
    axisPointer: { link: [{ xAxisIndex: 'all' }] },
    legend: {
      data: ['K线', 'MA5', 'MA10', 'MA20', 'MA60', 'BOLL'],
      top: 0, textStyle: { fontSize: 10 }
    },
    dataZoom: [
      { type: 'inside', xAxisIndex: [0, 1, 2, 3, 4], zoomOnMouseWheel: true, moveOnMouseMove: true },
      { type: 'slider', xAxisIndex: [0, 1, 2, 3, 4], bottom: 0, height: 18 }
    ],
    grid: [
      { left: '10%', right: '8%', top: 45, height: '42%' },
      { left: '10%', right: '8%', top: '58%', height: '8%' },
      { left: '10%', right: '8%', top: '69%', height: '9%' },
      { left: '10%', right: '8%', top: '81%', height: '7%' },
      { left: '10%', right: '8%', top: '91%', height: '7%' }
    ],
    xAxis: [
      { type: 'category', data: dates, gridIndex: 0, axisLabel: { show: false }, axisTick: { show: false } },
      { type: 'category', data: dates, gridIndex: 1, axisLabel: { show: false }, axisTick: { show: false } },
      { type: 'category', data: dates, gridIndex: 2, axisLabel: { show: false }, axisTick: { show: false } },
      { type: 'category', data: dates, gridIndex: 3, axisLabel: { show: false }, axisTick: { show: false } },
      { type: 'category', data: dates, gridIndex: 4, axisTick: { show: false },
        axisLabel: { fontSize: 9, formatter: function(v) { return v.slice(5); } } }
    ],
    yAxis: [
      { type: 'value', gridIndex: 0, scale: true, splitNumber: 5,
        axisLabel: { formatter: function(v) { return v.toFixed(2); }, fontSize: 10 } },
      { type: 'value', gridIndex: 1, splitNumber: 2,
        axisLabel: { formatter: function(v) { return (v/10000).toFixed(0) + '万'; }, fontSize: 9 } },
      { type: 'value', gridIndex: 2, splitNumber: 3,
        axisLabel: { formatter: function(v) { return v.toFixed(2); }, fontSize: 9 } },
      { type: 'value', gridIndex: 3, splitNumber: 2, min: 0, max: 100,
        axisLabel: { formatter: function(v) { return v.toFixed(0); }, fontSize: 9 } },
      { type: 'value', gridIndex: 4, splitNumber: 2, min: 0, max: 100,
        axisLabel: { formatter: function(v) { return v.toFixed(0); }, fontSize: 9 } }
    ],
    series: [
      // K-line (grid 0)
      { name: 'K线', type: 'candlestick', data: ohlc, xAxisIndex: 0, yAxisIndex: 0,
        itemStyle: { color: '#ef5350', color0: '#26a69a',
                     borderColor: '#ef5350', borderColor0: '#26a69a' } },
      // MAs (grid 0)
      { name: 'MA5', type: 'line', data: ma5, xAxisIndex: 0, yAxisIndex: 0,
        showSymbol: false, lineStyle: { width: 1, color: '#f5a623' }, z: 1 },
      { name: 'MA10', type: 'line', data: ma10, xAxisIndex: 0, yAxisIndex: 0,
        showSymbol: false, lineStyle: { width: 1, color: '#4a90d9' }, z: 1 },
      { name: 'MA20', type: 'line', data: ma20, xAxisIndex: 0, yAxisIndex: 0,
        showSymbol: false, lineStyle: { width: 1, color: '#7b2cbf' }, z: 1 },
      { name: 'MA60', type: 'line', data: ma60, xAxisIndex: 0, yAxisIndex: 0,
        showSymbol: false, lineStyle: { width: 1, color: '#50c878' }, z: 1 },
      // BOLL bands (grid 0)
      { name: 'BOLL', type: 'line', data: boll.upper, xAxisIndex: 0, yAxisIndex: 0,
        showSymbol: false, lineStyle: { width: 0.8, color: '#26a69a', type: 'dashed' }, z: 0 },
      { name: 'BOLL中', type: 'line', data: boll.middle, xAxisIndex: 0, yAxisIndex: 0,
        showSymbol: false, lineStyle: { width: 0.8, color: '#26a69a' }, z: 0 },
      { name: 'BOLL下', type: 'line', data: boll.lower, xAxisIndex: 0, yAxisIndex: 0,
        showSymbol: false, lineStyle: { width: 0.8, color: '#26a69a', type: 'dashed' }, z: 0 },
      // Volume (grid 1)
      { name: '成交量', type: 'bar', xAxisIndex: 1, yAxisIndex: 1,
        data: volumes.map(function(v, i) {
          return { value: v, itemStyle: {
            color: ohlc[i][1] >= ohlc[i][0] ? '#ef5350' : '#26a69a'
          }};
        }) },
      // MACD (grid 2)
      { name: 'MACD', type: 'bar', xAxisIndex: 2, yAxisIndex: 2,
        data: macd.histogram.map(function(v) {
          return { value: v, itemStyle: {
            color: (v || 0) >= 0 ? '#ef5350' : '#26a69a'
          }};
        }) },
      { name: 'DIF', type: 'line', data: macd.dif, xAxisIndex: 2, yAxisIndex: 2,
        showSymbol: false, lineStyle: { width: 1, color: '#f5a623' } },
      { name: 'DEA', type: 'line', data: macd.dea, xAxisIndex: 2, yAxisIndex: 2,
        showSymbol: false, lineStyle: { width: 1, color: '#4a90d9' } },
      // KDJ (grid 3)
      { name: 'K', type: 'line', data: kdj.k, xAxisIndex: 3, yAxisIndex: 3,
        showSymbol: false, lineStyle: { width: 1, color: '#f5a623' } },
      { name: 'D', type: 'line', data: kdj.d, xAxisIndex: 3, yAxisIndex: 3,
        showSymbol: false, lineStyle: { width: 1, color: '#4a90d9' } },
      { name: 'J', type: 'line', data: kdj.j, xAxisIndex: 3, yAxisIndex: 3,
        showSymbol: false, lineStyle: { width: 1, color: '#e91e63' } },
      // RSI (grid 4)
      { name: 'RSI', type: 'line', data: rsi, xAxisIndex: 4, yAxisIndex: 4,
        showSymbol: false, lineStyle: { width: 1.2, color: '#ff7f0e' },
        markLine: { silent: true, symbol: 'none',
          data: [
            { yAxis: 30, lineStyle: { color: '#26a69a', type: 'dashed', width: 0.8 } },
            { yAxis: 70, lineStyle: { color: '#ef5350', type: 'dashed', width: 0.8 } }
          ] } }
    ]
  }, { notMerge: true });
}

// ── Date controls ───────────────────────────────────────────────

function updateDateShortcuts(period) {
  var end = new Date();
  var start = new Date();
  if (period === '1m') start.setMonth(end.getMonth() - 1);
  else if (period === '3m') start.setMonth(end.getMonth() - 3);
  else if (period === '6m') start.setMonth(end.getMonth() - 6);
  else if (period === '1y') start.setFullYear(end.getFullYear() - 1);
  else if (period === 'ytd') { start = new Date(end.getFullYear(), 0, 1); }
  else if (period === 'all') {
    start = new Date(2000, 0, 1);
    // Keep end as today
  } else if (period >= 0) {
    // Numeric period in days
    start.setDate(end.getDate() - parseInt(period));
  }
  $('#dateStart').value = start.toISOString().slice(0, 10);
  $('#dateEnd').value = end.toISOString().slice(0, 10);
  document.querySelectorAll('.date-shortcut').forEach(function(b) {
    b.classList.toggle('active', b.getAttribute('data-period') === period);
  });
}

document.querySelectorAll('.date-shortcut').forEach(function(btn) {
  btn.addEventListener('click', function() {
    updateDateShortcuts(this.getAttribute('data-period'));
    if (_currentKlineStock) {
      loadKlineData(_currentKlineStock.code, _currentKlineStock.name);
    }
  });
});

$('#btnRefreshKline').addEventListener('click', function() {
  if (_currentKlineStock) {
    loadKlineData(_currentKlineStock.code, _currentKlineStock.name);
  }
});

// ── Watchlist (localStorage) ─────────────────────────────────────

const WATCHLIST_KEY = 'qts_watchlist';

function loadWatchlist() {
  try {
    var raw = localStorage.getItem(WATCHLIST_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch(e) { return []; }
}

function saveWatchlist(list) {
  localStorage.setItem(WATCHLIST_KEY, JSON.stringify(list.slice(0, 50)));
}

function isWatched(code) {
  return loadWatchlist().some(function(s) { return s.code === code; });
}

function addToWatchlist(code, name) {
  var list = loadWatchlist();
  if (!list.some(function(s) { return s.code === code; })) {
    list.push({ code: code, name: name, addedAt: new Date().toISOString() });
    saveWatchlist(list);
  }
  renderWatchlist();
}

function removeFromWatchlist(code) {
  var list = loadWatchlist().filter(function(s) { return s.code !== code; });
  saveWatchlist(list);
  renderWatchlist();
}

function toggleWatchlist(code, name) {
  if (isWatched(code)) {
    removeFromWatchlist(code);
  } else {
    addToWatchlist(code, name);
  }
  // Refresh dropdown stars if open
  var dd = $('#searchDropdown');
  if (dd.classList.contains('active')) {
    dd.querySelectorAll('.star-btn').forEach(function(btn) {
      var c = btn.getAttribute('data-code');
      if (c === code) {
        var w = isWatched(c);
        btn.classList.toggle('watched', w);
        btn.innerHTML = w ? '&#9733;' : '&#9734;';
      }
    });
  }
}

function renderWatchlist() {
  var list = loadWatchlist();
  var container = $('#watchlistItems');
  $('#watchlistCount').textContent = list.length + '只';

  if (!list.length) {
    container.innerHTML = '<div class="watchlist-empty">搜索股票并点击 <b>&#9734;</b> 添加到自选</div>';
    return;
  }

  container.innerHTML = list.map(function(s) {
    return '<div class="watchlist-tag" data-code="' + s.code + '" data-name="' + s.name + '">' +
      '<span class="tag-star">&#9733;</span>' +
      '<span class="tag-code">' + s.code + '</span>' +
      '<span class="tag-name">' + s.name + '</span>' +
      '<span class="tag-price" id="wp_' + s.code + '">--</span>' +
      '<span class="tag-remove" data-code="' + s.code + '" title="移除自选">&times;</span>' +
    '</div>';
  }).join('');

  // Click on tag -> load K-line
  container.querySelectorAll('.watchlist-tag').forEach(function(tag) {
    tag.addEventListener('click', function(e) {
      if (e.target.classList.contains('tag-remove')) return;
      selectStock(this.getAttribute('data-code'), this.getAttribute('data-name'));
    });
  });

  // Remove button
  container.querySelectorAll('.tag-remove').forEach(function(btn) {
    btn.addEventListener('click', function(e) {
      e.stopPropagation();
      removeFromWatchlist(this.getAttribute('data-code'));
    });
  });
}

// Update watchlist prices from K-line data
function refreshWatchlistPrices() {
  var list = loadWatchlist();
  list.forEach(function(s) {
    var el = $('#wp_' + s.code);
    if (!el) return;
    // Fetch latest data for price
    fetchJSON('/api/stock/' + encodeURIComponent(s.code) + '/kline?start=' +
      new Date(Date.now() - 30*86400000).toISOString().slice(0,10) +
      '&end=' + new Date().toISOString().slice(0,10)
    ).then(function(data) {
      if (data.ohlc && data.ohlc.length) {
        var last = data.ohlc[data.ohlc.length - 1];
        var price = last[1]; // close
        var prev = data.ohlc.length > 1 ? data.ohlc[data.ohlc.length - 2][1] : price;
        var cls = price >= prev ? 'color:#198754;' : 'color:#dc3545;';
        el.setAttribute('style', cls);
        el.textContent = price.toFixed(2);
      }
    }).catch(function() {});
  });
}

// ── Market overview ──────────────────────────────────────────────

function loadMarketOverview() {
  fetchJSON('/api/market/overview').then(function(data) {
    if (data.error) return;
    $('#marketUpdateTime').textContent = '更新: ' + (data.updated_at || '');

    // Render indices
    var indicesHtml = (data.indices || []).map(function(idx) {
      var cls = idx.change_pct >= 0 ? 'positive' : 'negative';
      var arrow = idx.change_pct >= 0 ? '↑' : '↓';
      return '<span style="white-space:nowrap;"><b>' + idx.name + '</b> ' +
        idx.close.toFixed(2) +
        ' <span style="color:var(--' + (idx.change_pct >= 0 ? 'success' : 'danger') + ');">' +
        arrow + Math.abs(idx.change_pct).toFixed(2) + '%</span></span>';
    }).join(' <span style="color:#ccc;">|</span> ');
    $('#marketIndices').innerHTML = indicesHtml || '<span style="color:#999;">指数数据获取中...</span>';

    // Render stock list sorted by change_pct descending
    var stocks = (data.stocks || []).sort(function(a, b) { return b.change_pct - a.change_pct; });
    var stockHtml = stocks.map(function(s) {
      var cls = s.change_pct >= 0 ? 'positive' : 'negative';
      var arrow = s.change_pct >= 0 ? '+' : '';
      return '<tr style="cursor:pointer;" onclick="selectStock(\'' + s.code + '\',\'' + s.name + '\')">' +
        '<td style="font-weight:600;">' + s.code + '</td>' +
        '<td>' + s.name + '</td>' +
        '<td class="number">' + s.close.toFixed(2) + '</td>' +
        '<td class="number" style="color:var(--' + (s.change_pct >= 0 ? 'success' : 'danger') + ');">' +
        arrow + s.change_pct.toFixed(2) + '%</td>' +
        '<td class="number">' + (s.volume/10000).toFixed(0) + '万</td>' +
        '</tr>';
    }).join('');
    $('#marketStockList').innerHTML = stockHtml || '<tr><td colspan="5" style="text-align:center;color:#999;">暂无数据</td></tr>';
  }).catch(function(err) {
    $('#marketUpdateTime').textContent = '获取失败';
    console.error('Market overview error:', err);
  });
}

// ── Global keyboard shortcuts ────────────────────────────────────

document.addEventListener('keydown', function(e) {
  if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
    e.preventDefault();
    // Switch to quotes tab and focus search
    document.querySelectorAll('.tab-btn').forEach(function(b) { b.classList.remove('active'); });
    document.querySelector('.tab-btn[data-tab="quotes"]').classList.add('active');
    document.querySelectorAll('.tab-content').forEach(function(tc) { tc.classList.remove('active'); });
    $('#tab-quotes').classList.add('active');
    initKlineChart();
    $('#stockSearch').focus();
  }
});

// ── Init ────────────────────────────────────────────────────────

(async function init() {
  await initStrategySelector();
  await loadAll();

  // Load watchlist
  renderWatchlist();
  setTimeout(refreshWatchlistPrices, 1000);

  // Set default date range
  var end = new Date();
  var start = new Date();
  start.setFullYear(end.getFullYear() - 1);
  $('#dateStart').value = start.toISOString().slice(0, 10);
  $('#dateEnd').value = end.toISOString().slice(0, 10);

  // Auto-load market overview if quotes tab is active
  if (document.getElementById('tab-quotes').classList.contains('active')) {
    loadMarketOverview();
  }
})();
</script>

</body>
</html>"""


@app.route('/')
def index():
    return render_template_string(INDEX_HTML)


if __name__ == '__main__':
    use_synthetic = '--synthetic' in sys.argv
    print("=" * 60)
    print("  QTS Web Dashboard")
    print("  http://127.0.0.1:5000")
    print("=" * 60)
    print()
    if use_synthetic:
        print("模式: 模拟数据 (--synthetic)")
        _data_source = "synthetic"
        idx, smap, names = _generate_synthetic_data()
        _raw_data_cache = {'index_df': idx, 'stock_map': smap, 'names': names}
        _stock_names = names
    else:
        print("模式: AKShare 真实数据")
        print("正在拉取行情数据...")
        _get_raw_data()
        print(f"数据源={_data_source}")

    print("正在运行默认策略回测...")
    _current_result = _run_backtest_for_strategy("ashare_swing")
    _result_cache["ashare_swing"] = _current_result
    nav = _current_result.portfolio_df['nav'].iloc[-1]
    print(f"回测完成, 数据源={_data_source}, 最终净值={nav:,.2f}")
    print("启动服务器...")
    app.run(host='0.0.0.0', port=5000, debug=False)
