"""真实市场数据回测 — A股散户波段策略 v1.0.0

使用 AKShare 拉取沪深300指数和个股真实数据,
运行完整的买卖规则回测。

运行: py -3.12 run_live_backtest.py
"""

import sys
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import akshare as ak

from qts.engine.event_loop import BacktestEngine
from qts.strategy.builtin.ashare_swing import AshareSwingStrategy
from qts.visualization.equity import plot_equity_with_drawdown
from qts.visualization.dashboard import plot_dashboard
from qts.visualization.monthly import plot_monthly_heatmap

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def fetch_index(symbol: str, start: str, end: str) -> pd.DataFrame:
    """获取指数日线数据 (沪深300等)"""
    # symbol: 'sh000300' for CSI300
    raw = ak.stock_zh_index_daily(symbol=symbol)
    raw['date'] = pd.to_datetime(raw['date'])
    raw = raw[(raw['date'] >= start) & (raw['date'] <= end)]
    raw = raw.rename(columns={'volume': 'volume'})
    raw['amount'] = raw.get('amount', raw['close'] * raw['volume'])
    return raw[['date', 'open', 'high', 'low', 'close', 'volume', 'amount']].reset_index(drop=True)


def fetch_stock(symbol: str, start: str, end: str) -> pd.DataFrame:
    """获取个股日线数据 (前复权)

    symbol: 6位数字代码
    自动判断交易所前缀: 60->sh, 00/30->sz, 68->sh
    """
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

    # 按日期过滤
    raw = raw[(raw['date'] >= start) & (raw['date'] <= end)]

    # 统一列名
    raw['volume'] = raw['volume'].astype(float)
    if 'amount' not in raw.columns:
        raw['amount'] = raw['close'] * raw['volume']

    result = raw[['date', 'open', 'high', 'low', 'close', 'volume', 'amount']].copy()
    result = result.sort_values('date').reset_index(drop=True)
    return result


# ============================================================
# 1. 拉取数据
# ============================================================
print('=' * 65)
print('  拉取真实市场数据...')
print('=' * 65)

START = '2021-01-01'
END = '2023-12-31'

# 沪深300指数
print('获取沪深300指数...')
index_df = fetch_index('sh000300', START, END)
print(f'  沪深300: {len(index_df)} 条 ({index_df["date"].iloc[0].date()} ~ {index_df["date"].iloc[-1].date()})')

# 精选测试股票池: 覆盖不同板块和风格
test_stocks = {
    '000001': '平安银行',
    '600519': '贵州茅台',
    '300750': '宁德时代',
    '002230': '科大讯飞',
    '600048': '保利发展',
}

stock_data: dict[str, pd.DataFrame] = {}
for code, name in test_stocks.items():
    try:
        df = fetch_stock(code, START, END)
        print(f'  {code} {name}: {len(df)} 条')
        stock_data[code] = df
    except Exception as e:
        print(f'  {code} {name}: 失败 - {str(e)[:60]}')

# ============================================================
# 2. 运行回测
# ============================================================
print()
print('=' * 65)
print('  运行 A股散户波段策略 v1.0.0')
print('=' * 65)

engine = BacktestEngine(market='ashare', initial_cash=200_000)

# 添加指数
engine.add_data('000300', index_df)

# 添加个股
for code, df in stock_data.items():
    engine.add_data(code, df)

# 配置策略（使用说明书中的严格参数）
engine.add_strategy(
    AshareSwingStrategy,
    initial_capital=200_000,
    max_single_pct=0.30,
    max_positions=3,
    index_symbol='000300',
    ma_fast=20,
    ma_slow=60,
    ma_market=250,
    volume_ratio=1.5,
    rsi_low=50,
    rsi_high=80,
    stop_loss_pct=0.08,
    trailing_trigger=0.05,
    trailing_pct=0.08,
    high_lookback=20,
)

result = engine.run()

# ============================================================
# 3. 结果展示
# ============================================================
print()
print(result.summary())

trades = result.trades_df
if not trades.empty:
    print()
    print('-' * 65)
    print(f'  交易明细 ({len(trades)} 笔)')
    print('-' * 65)
    for _, t in trades.iterrows():
        d = 'BUY' if t['direction'] == 'BUY' else 'SELL'
        print(f'  {t["timestamp"]}  {d}  {t["symbol"]:6s}  '
              f'{t["quantity"]:5d}股  @{t["price"]:.2f}  '
              f'金额={t["turnover"]:>10,.0f}  佣金={t["commission"]:.2f}')

    # 按策略说明书的统计方式
    buys = trades[trades['direction'] == 'BUY']
    sells = trades[trades['direction'] == 'SELL']
    print(f'\n  买入: {len(buys)}笔  卖出: {len(sells)}笔')
    if len(sells) > 0:
        # 用 round trip 盈亏
        pnls = result._round_trip_pnls()
        wins = (pnls > 0).sum()
        losses = (pnls <= 0).sum()
        print(f'  胜率: {wins}/{len(pnls)} = {wins/len(pnls)*100:.1f}%' if len(pnls) > 0 else '')
else:
    print('\n  策略在回测期内未产生交易信号。')
    print('  可能原因: 5条买入规则在所选股票上未同时满足。')
    print('  建议: 扩大股票池, 或回测更长的历史区间。')

# ============================================================
# 4. 生成图表
# ============================================================
print()
print('生成可视化...')

if not result.portfolio_df.empty and len(result.trades_df) > 0:
    fig1 = plot_equity_with_drawdown(
        result.equity_curve,
        title='A股散户波段策略 — 真实数据回测 (2021-2023)'
    )
    fig1.savefig('output_live_equity.png', dpi=150, bbox_inches='tight')
    print('  output_live_equity.png')

    fig2 = plot_dashboard(result)
    fig2.savefig('output_live_dashboard.png', dpi=150, bbox_inches='tight')
    print('  output_live_dashboard.png')

    if len(result.daily_returns) > 40:
        fig3 = plot_monthly_heatmap(result.daily_returns,
                                    title='月度收益热力图 — 真实数据')
        fig3.savefig('output_live_monthly.png', dpi=150, bbox_inches='tight')
        print('  output_live_monthly.png')

print()
print('完成!')
