"""Export a standalone HTML dashboard with all backtest data embedded.

Generates a single .html file that works offline — no server needed.
Open it directly in any browser.

Usage:
    py -3.12 export_dashboard.py                # Real data from AKShare
    py -3.12 export_dashboard.py --synthetic    # Synthetic fallback data
"""

import sys
sys.path.insert(0, '.')

import json
import logging
import numpy as np
import pandas as pd

from qts.engine.event_loop import BacktestEngine
from qts.strategy.builtin.ashare_swing import AshareSwingStrategy
from qts.analysis.metrics import all_metrics
from qts.analysis.returns import monthly_returns, rolling_sharpe

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

START_DATE = '2021-01-01'
END_DATE = '2023-12-31'

STOCK_POOL = {
    '000001': '平安银行',
    '600519': '贵州茅台',
    '300750': '宁德时代',
    '002230': '科大讯飞',
    '600048': '保利发展',
}


# ═══════════════════════════════════════════════════════════════
#  Data fetching
# ═══════════════════════════════════════════════════════════════

def _fetch_index_akshare(symbol, start, end):
    import akshare as ak
    raw = ak.stock_zh_index_daily(symbol=symbol)
    raw['date'] = pd.to_datetime(raw['date'])
    raw = raw[(raw['date'] >= start) & (raw['date'] <= end)]
    raw['amount'] = raw.get('amount', raw['close'] * raw['volume'])
    return raw[['date', 'open', 'high', 'low', 'close', 'volume', 'amount']].reset_index(drop=True)


def _fetch_stock_akshare(symbol, start, end):
    import akshare as ak
    if symbol.startswith(('60', '68')):
        full_symbol = f'sh{symbol}'
    else:
        full_symbol = f'sz{symbol}'
    start_fmt = start.replace('-', '')
    end_fmt = end.replace('-', '')
    raw = ak.stock_zh_a_daily(symbol=full_symbol, start_date=start_fmt, end_date=end_fmt, adjust='qfq')
    raw['date'] = pd.to_datetime(raw['date'])
    raw = raw[(raw['date'] >= start) & (raw['date'] <= end)]
    raw['volume'] = raw['volume'].astype(float)
    if 'amount' not in raw.columns:
        raw['amount'] = raw['close'] * raw['volume']
    result = raw[['date', 'open', 'high', 'low', 'close', 'volume', 'amount']].copy()
    return result.sort_values('date').reset_index(drop=True)


def _fetch_real_data():
    logger.info("正在从 AKShare 拉取真实行情数据...")
    logger.info("  获取沪深300指数...")
    index_df = _fetch_index_akshare('sh000300', START_DATE, END_DATE)
    logger.info("  沪深300: %d 条 (%s ~ %s)", len(index_df),
                index_df['date'].iloc[0].date(), index_df['date'].iloc[-1].date())
    stock_data = {}
    names = {}
    for code, name in STOCK_POOL.items():
        try:
            df = _fetch_stock_akshare(code, START_DATE, END_DATE)
            logger.info("  %s %s: %d 条", code, name, len(df))
            stock_data[code] = df
            names[code] = name
        except Exception as exc:
            logger.warning("  %s %s: 拉取失败 — %s", code, name, str(exc)[:80])
    return index_df, stock_data, names


def _generate_synthetic_data():
    np.random.seed(123)
    dates = pd.date_range(START_DATE, END_DATE, freq='B')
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
            'date': dates_arr, 'open': open_px, 'high': high_px, 'low': low_px,
            'close': close_array, 'volume': volume.astype(int), 'amount': close_array * volume,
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
#  HTML template
# ═══════════════════════════════════════════════════════════════

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>QTS — 量化交易系统仪表盘</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.0/dist/echarts.min.js"></script>
<style>
  :root {
    --bg: #f0f2f5; --card-bg: #ffffff; --text: #1a1a2e;
    --text-secondary: #6c757d; --primary: #1f77b4; --danger: #dc3545;
    --success: #198754; --warning: #ff7f0e; --border: #e8eaed;
    --shadow: 0 1px 3px rgba(0,0,0,0.06), 0 1px 2px rgba(0,0,0,0.04); --radius: 12px;
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  .header {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    color: #fff; padding: 1.5rem 2rem; box-shadow: 0 2px 8px rgba(0,0,0,0.15);
  }
  .header h1 { font-size: 1.5rem; font-weight: 700; letter-spacing: -0.02em; }
  .header .subtitle { font-size: 0.85rem; opacity: 0.7; margin-top: 0.25rem; }
  .container { max-width: 1440px; margin: 0 auto; padding: 1.5rem 2rem; }
  .metric-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 1rem; margin-bottom: 1.5rem;
  }
  .metric-card {
    background: var(--card-bg); border-radius: var(--radius);
    padding: 1.2rem 1.5rem; box-shadow: var(--shadow);
    transition: transform 0.15s;
  }
  .metric-card:hover { transform: translateY(-2px); }
  .metric-label {
    font-size: 0.78rem; color: var(--text-secondary); text-transform: uppercase;
    letter-spacing: 0.05em; margin-bottom: 0.35rem;
  }
  .metric-value { font-size: 1.6rem; font-weight: 700; font-variant-numeric: tabular-nums; }
  .metric-value.positive { color: var(--success); }
  .metric-value.negative { color: var(--danger); }
  .metric-value.neutral { color: var(--primary); }
  .panel {
    background: var(--card-bg); border-radius: var(--radius);
    box-shadow: var(--shadow); margin-bottom: 1.5rem; overflow: hidden;
  }
  .panel-header {
    padding: 1rem 1.5rem; border-bottom: 1px solid var(--border);
    font-weight: 600; font-size: 0.95rem;
    display: flex; justify-content: space-between; align-items: center;
  }
  .panel-body { padding: 0.5rem; }
  .chart { width: 100%; height: 420px; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }
  .grid-3 { display: grid; grid-template-columns: 2fr 1fr; gap: 1.5rem; }
  .trade-table-wrap { max-height: 400px; overflow-y: auto; }
  .trade-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
  .trade-table th {
    position: sticky; top: 0; background: #f8f9fa; padding: 0.6rem 0.8rem;
    text-align: left; font-weight: 600; border-bottom: 2px solid var(--border);
    font-size: 0.75rem; color: var(--text-secondary); text-transform: uppercase;
  }
  .trade-table td { padding: 0.5rem 0.8rem; border-bottom: 1px solid var(--border); }
  .trade-table tr:hover td { background: #f8f9fa; }
  .badge { display: inline-block; padding: 0.15em 0.55em; border-radius: 4px; font-size: 0.75rem; font-weight: 600; }
  .badge-buy { background: #d4edda; color: #155724; }
  .badge-sell { background: #f8d7da; color: #721c24; }
  .number { font-variant-numeric: tabular-nums; }
  .data-badge {
    display: inline-block; padding: 2px 10px; border-radius: 4px;
    font-size: 0.8rem; font-weight: 600; margin-left: 8px;
  }
  .data-badge.real { background: rgba(25,135,84,0.2); color: #198754; }
  .data-badge.synthetic { background: rgba(255,255,255,0.15); color: #ccc; }
  .footer {
    text-align: center; padding: 2rem; color: var(--text-secondary);
    font-size: 0.78rem;
  }
  @media (max-width: 1024px) {
    .grid-2, .grid-3 { grid-template-columns: 1fr; }
    .metric-grid { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }
    .container { padding: 1rem; } .chart { height: 320px; }
  }
  @media (max-width: 640px) {
    .metric-grid { grid-template-columns: repeat(2, 1fr); }
  }
</style>
</head>
<body>

<div class="header">
  <h1>QTS · 量化交易系统</h1>
  <div class="subtitle">
    A股散户波段策略 v1.0.0 ｜ 回测仪表盘
    | __PERIOD_START__ ~ __PERIOD_END__
    <span class="data-badge __DATA_SOURCE_CLS__">__DATA_SOURCE_LABEL__</span>
  </div>
</div>

<div class="container">

  <div class="metric-grid">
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

  <div class="grid-3" style="margin-bottom: 1.5rem;">
    <div class="panel">
      <div class="panel-header">净值曲线 & 回撤</div>
      <div class="panel-body"><div class="chart" id="chartEquity"></div></div>
    </div>
    <div class="panel">
      <div class="panel-header">风险管理指标</div>
      <div class="panel-body"><div class="chart" id="chartRiskGauge" style="height:420px;"></div></div>
    </div>
  </div>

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

  <div class="panel">
    <div class="panel-header">滚动夏普比率 (252日)</div>
    <div class="panel-body"><div class="chart" id="chartRollingSharpe" style="height:300px;"></div></div>
  </div>

  <div class="panel">
    <div class="panel-header">
      交易明细
      <span style="font-weight:400;font-size:0.8rem;color:var(--text-secondary);" id="tradeCount"></span>
    </div>
    <div class="panel-body">
      <div class="trade-table-wrap">
        <table class="trade-table">
          <thead>
            <tr><th>日期</th><th>方向</th><th>标的</th><th>数量(股)</th><th>价格</th><th>金额</th><th>佣金</th></tr>
          </thead>
          <tbody id="tradeBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <div class="footer">
    Exported __EXPORT_TIME__ | Data: __STOCK_LIST__ | QTS Quantitative Trading System
  </div>

</div>

<script>
// ═══════════════════════════════════════════════════════════════
//  Embedded backtest data
// ═══════════════════════════════════════════════════════════════
var EMBEDDED = __DATA_JSON__;

// ═══════════════════════════════════════════════════════════════
//  Rendering (same logic as the web server version)
// ═══════════════════════════════════════════════════════════════
const $ = (s) => document.querySelector(s);

function fmtMoney(v) {
  if (v == null) return '--';
  return '¥' + v.toLocaleString('zh-CN', {minimumFractionDigits: 0, maximumFractionDigits: 0});
}
function fmtPct(v, digits) {
  if (v == null) return '--';
  var p = (v * 100).toFixed(digits || 2);
  return (v >= 0 ? '+' : '') + p + '%';
}
function clsPct(v) {
  if (v == null) return 'neutral';
  return v >= 0 ? 'positive' : 'negative';
}

function initChart(domId) {
  var el = document.getElementById(domId);
  var chart = echarts.init(el);
  new ResizeObserver(function() { chart.resize(); }).observe(el);
  window.addEventListener('resize', function() { chart.resize(); });
  return chart;
}

var chartEquity = initChart('chartEquity');
var chartMonthly = initChart('chartMonthly');
var chartReturnsDist = initChart('chartReturnsDist');
var chartRollingSharpe = initChart('chartRollingSharpe');
var chartRiskGauge = initChart('chartRiskGauge');

// ── Render ─────────────────────────────────────────────────────

(function() {
  var m = EMBEDDED.summary;
  var stockNames = EMBEDDED.stocks || {};

  // Metrics
  document.getElementById('mTotalReturn').textContent = fmtPct(m.total_return);
  document.getElementById('mTotalReturn').className = 'metric-value ' + clsPct(m.total_return);
  document.getElementById('mAnnReturn').textContent = fmtPct(m.annualized_return);
  document.getElementById('mAnnReturn').className = 'metric-value ' + clsPct(m.annualized_return);
  document.getElementById('mSharpe').textContent = (m.sharpe_ratio || 0).toFixed(2);
  document.getElementById('mMaxDD').textContent = fmtPct(m.max_drawdown);
  document.getElementById('mWinRate').textContent = fmtPct(m.win_rate, 1);
  var pf = m.profit_factor;
  document.getElementById('mProfitFactor').textContent = (pf === null || !isFinite(pf)) ? '∞' : (pf || 0).toFixed(2);
  document.getElementById('mTotalTrades').textContent = m.total_trades || 0;
  document.getElementById('mFinalNav').textContent = fmtMoney(m.final_nav);

  // Equity + Drawdown
  var eq = EMBEDDED.equity;
  chartEquity.setOption({
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'cross', crossStyle: { color: '#999' } },
      formatter: function(params) {
        var d = params[0];
        return '<b>' + d.axisValue + '</b><br/>净值: ¥' +
          d.value.toLocaleString('zh-CN', {minimumFractionDigits: 0, maximumFractionDigits: 0});
      }
    },
    legend: { data: ['净值', '回撤'], bottom: 0 },
    grid: { left: '3%', right: '4%', bottom: '12%', top: '8%' },
    xAxis: { type: 'category', data: eq.dates, boundaryGap: false,
      axisLabel: { formatter: function(v) { return v.slice(0, 7); } } },
    yAxis: [
      { type: 'value', name: '净值 (¥)',
        axisLabel: { formatter: function(v) { return (v/10000).toFixed(0) + '万'; } } },
      { type: 'value', name: '回撤',
        axisLabel: { formatter: function(v) { return (v*100).toFixed(0) + '%'; } } }
    ],
    series: [
      { name: '净值', type: 'line', data: eq.nav, smooth: false,
        lineStyle: { width: 1.5, color: '#1f77b4' },
        areaStyle: { color: 'rgba(31,119,180,0.08)' }, showSymbol: false },
      { name: '回撤', type: 'line', data: eq.drawdown, yAxisIndex: 1, smooth: false,
        lineStyle: { width: 0.8, color: '#dc3545' },
        areaStyle: { color: 'rgba(220,53,69,0.15)' }, showSymbol: false }
    ]
  });

  // Risk gauges
  chartRiskGauge.setOption({
    tooltip: { trigger: 'item' },
    series: [
      { type: 'gauge', center: ['25%', '55%'], radius: '50%',
        startAngle: 210, endAngle: -30, min: -1, max: 1,
        detail: { formatter: '{value}', fontSize: 13, offsetCenter: [0, '55%'] },
        data: [{ value: parseFloat((m.max_drawdown || 0).toFixed(3)), name: '最大回撤' }],
        axisLine: { lineStyle: { width: 12,
          color: [[0.3, '#dc3545'], [0.6, '#ff7f0e'], [1, '#198754']] } },
        pointer: { length: '70%', width: 4 }, axisTick: { show: false },
        splitLine: { show: false }, axisLabel: { show: false } },
      { type: 'gauge', center: ['75%', '55%'], radius: '50%',
        startAngle: 210, endAngle: -30, min: -2, max: 4,
        detail: { formatter: '{value}', fontSize: 13, offsetCenter: [0, '55%'] },
        data: [{ value: parseFloat(Math.min(m.sharpe_ratio || 0, 4).toFixed(2)), name: '夏普比率' }],
        axisLine: { lineStyle: { width: 12,
          color: [[0.3, '#dc3545'], [0.5, '#ff7f0e'], [0.7, '#1f77b4'], [1, '#198754']] } },
        pointer: { length: '70%', width: 4 }, axisTick: { show: false },
        splitLine: { show: false }, axisLabel: { show: false } }
    ],
    graphic: [
      { type: 'text', left: '17%', bottom: 10, style: { text: '回撤', fontSize: 11, fill: '#666' } },
      { type: 'text', left: '74%', bottom: 10, style: { text: '夏普', fontSize: 11, fill: '#666' } }
    ]
  });

  // Monthly heatmap
  var mo = EMBEDDED.monthly;
  if (mo.years.length) {
    var monthLabels = ['', 'Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
    var xLabels = mo.months.map(function(m) { return monthLabels[m] || m + '月'; });
    chartMonthly.setOption({
      tooltip: { formatter: function(p) {
        return mo.years[p.value[0]] + '年 ' + mo.months[p.value[1]] + '月<br/>收益: <b>' + p.value[2] + '%</b>';
      }},
      grid: { left: '8%', right: '5%', bottom: '8%', top: '5%' },
      xAxis: { type: 'category', data: xLabels, axisLabel: { fontSize: 10 }, splitArea: { show: true } },
      yAxis: { type: 'category', data: mo.years, axisLabel: { fontSize: 10 } },
      visualMap: { min: -15, max: 15, calculable: true, orient: 'horizontal',
        left: 'center', bottom: 0,
        inRange: { color: ['#dc3545', '#f8d7da', '#f8f9fa', '#d4edda', '#198754'] },
        textStyle: { color: '#666', fontSize: 10 } },
      series: [{ type: 'heatmap', data: mo.data, label: { show: true, fontSize: 9,
        formatter: function(p) { return p.value[2] != null ? p.value[2].toFixed(1) : ''; } },
        emphasis: { itemStyle: { shadowBlur: 10, shadowColor: 'rgba(0,0,0,0.25)' } } }]
    });
  }

  // Daily returns histogram
  var rets = EMBEDDED.daily_returns;
  if (rets.length) {
    chartReturnsDist.setOption({
      tooltip: { trigger: 'axis' },
      grid: { left: '3%', right: '4%', bottom: '8%', top: '8%' },
      xAxis: { name: '日收益 (%)', axisLabel: { formatter: function(v) { return v + '%'; } } },
      yAxis: { name: '频次' },
      series: [{ type: 'histogram', data: rets, barWidth: '99%',
        itemStyle: { color: function(params) {
          return params.value[0] >= 0 ? '#198754' : '#dc3545';
        }} }]
    });
  }

  // Rolling Sharpe
  var rs = EMBEDDED.rolling_sharpe;
  if (rs.dates.length) {
    chartRollingSharpe.setOption({
      tooltip: { trigger: 'axis' },
      grid: { left: '3%', right: '4%', bottom: '8%', top: '8%' },
      xAxis: { type: 'category', data: rs.dates, boundaryGap: false },
      yAxis: { name: 'Sharpe', axisLabel: { formatter: function(v) { return v.toFixed(1); } } },
      series: [{ type: 'line', data: rs.values, smooth: true,
        lineStyle: { width: 1.5, color: '#ff7f0e' }, showSymbol: false,
        markLine: { silent: true,
          data: [{ yAxis: 0, lineStyle: { color: '#aaa', type: 'dashed' } }] } }]
    });
  }

  // Trades
  var trades = EMBEDDED.trades;
  var tbody = document.getElementById('tradeBody');
  document.getElementById('tradeCount').textContent = '(' + trades.length + ' 笔)';
  if (trades.length) {
    tbody.innerHTML = trades.map(function(t) {
      var badge = t.direction === 'BUY'
        ? '<span class="badge badge-buy">买入</span>'
        : '<span class="badge badge-sell">卖出</span>';
      var displayName = stockNames[t.symbol] || t.symbol;
      return '<tr><td>' + t.timestamp.slice(0, 10) + '</td><td>' + badge +
        '</td><td title="' + t.symbol + '">' + displayName + '</td>' +
        '<td class="number">' + t.quantity.toLocaleString() + '</td>' +
        '<td class="number">¥' + t.price.toFixed(2) + '</td>' +
        '<td class="number">¥' + t.turnover.toLocaleString('zh-CN', {maximumFractionDigits: 0}) + '</td>' +
        '<td class="number">¥' + t.commission.toFixed(2) + '</td></tr>';
    }).join('');
  } else {
    tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;padding:2rem;color:#999;">无交易记录</td></tr>';
  }
})();
</script>

</body>
</html>"""


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════

def main():
    use_synthetic = '--synthetic' in sys.argv

    if use_synthetic:
        logger.info("使用模拟数据")
        index_data, stock_map, names = _generate_synthetic_data()
        data_source_label = '模拟数据'
        data_source_cls = 'synthetic'
    else:
        logger.info("使用 AKShare 真实数据")
        index_data, stock_map, names = _fetch_real_data()
        data_source_label = 'AKShare 真实数据'
        data_source_cls = 'real'

    # Run backtest
    engine = BacktestEngine(market='ashare', initial_cash=200_000)
    engine.add_data('000300', index_data)
    for code, df in stock_map.items():
        engine.add_data(code, df)
    engine.add_strategy(
        AshareSwingStrategy,
        initial_capital=200_000,
        max_single_pct=0.30,
        max_positions=3,
        index_symbol='000300',
    )
    result = engine.run()

    # Extract all data
    returns = result.daily_returns
    nav = result.equity_curve
    pnls = result._round_trip_pnls()

    summary = all_metrics(returns, nav, pnls)
    summary['market'] = result.market.upper()
    summary['initial_cash'] = result.initial_cash
    summary['final_nav'] = float(result.portfolio_df['nav'].iloc[-1]) if not result.portfolio_df.empty else result.initial_cash
    start_d = str(result.portfolio_df['date'].iloc[0].date()) if not result.portfolio_df.empty else ''
    end_d = str(result.portfolio_df['date'].iloc[-1].date()) if not result.portfolio_df.empty else ''

    # Equity curve
    df = result.portfolio_df.set_index('date')
    nav_series = df['nav']
    peak = nav_series.cummax()
    dd = (nav_series - peak) / peak
    equity_data = {
        'dates': [str(d.date()) for d in nav_series.index],
        'nav': [float(v) for v in nav_series.values],
        'drawdown': [float(v) for v in dd.values],
    }

    # Monthly returns
    monthly = monthly_returns(returns)
    monthly_df = monthly.reset_index()
    monthly_df['year'] = monthly_df['date'].dt.year
    monthly_df['month'] = monthly_df['date'].dt.month
    pivot = monthly_df.pivot(index='year', columns='month', values='daily_return')
    years_list = [int(y) for y in pivot.index.tolist()]
    months_list = [int(m) for m in pivot.columns.tolist()]
    monthly_data = []
    for yi, year in enumerate(years_list):
        for mi, month in enumerate(months_list):
            val = pivot.iloc[yi, mi]
            if not pd.isna(val):
                monthly_data.append([yi, mi, round(float(val) * 100, 2)])

    # Trades
    trades_df = result.trades_df
    trade_list = []
    if not trades_df.empty:
        for _, t in trades_df.iterrows():
            trade_list.append({
                'timestamp': str(t['timestamp']),
                'symbol': t['symbol'],
                'direction': t['direction'],
                'quantity': int(t['quantity']),
                'price': float(t['price']),
                'turnover': float(t['turnover']),
                'commission': float(t['commission']),
            })

    # Daily returns
    rets_list = [round(float(v) * 100, 4) for v in returns.dropna().values]

    # Rolling Sharpe
    window = min(252, len(returns) // 2)
    roll = rolling_sharpe(returns, window=window).dropna()
    rolling_sharpe_data = {
        'dates': [str(d.date()) for d in roll.index],
        'values': [round(float(v), 4) for v in roll.values],
    }

    # Build embedded JSON
    embedded = {
        'summary': summary,
        'equity': equity_data,
        'monthly': {'years': years_list, 'months': months_list, 'data': monthly_data},
        'trades': trade_list,
        'daily_returns': rets_list,
        'rolling_sharpe': rolling_sharpe_data,
        'stocks': names,
    }

    from datetime import datetime
    stock_list_str = '、'.join(names.values())

    html = (HTML_TEMPLATE
        .replace('__PERIOD_START__', start_d)
        .replace('__PERIOD_END__', end_d)
        .replace('__DATA_SOURCE_CLS__', data_source_cls)
        .replace('__DATA_SOURCE_LABEL__', data_source_label)
        .replace('__STOCK_LIST__', stock_list_str)
        .replace('__EXPORT_TIME__', datetime.now().strftime('%Y-%m-%d %H:%M'))
        .replace('__DATA_JSON__', json.dumps(embedded, ensure_ascii=False, indent=2)))

    out_path = 'dashboard.html'
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)

    logger.info("=" * 60)
    logger.info("  仪表盘已保存到: %s", out_path)
    logger.info("  文件大小: %.0f KB", len(html) / 1024)
    logger.info("  用浏览器直接打开即可, 无需服务器")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
