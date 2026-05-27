"""A股散户波段策略 v1.0.0 — 回测验证

用带趋势结构的数据触发策略信号, 验证完整买卖链路。

运行: py -3.12 run_ashare_swing.py
"""

import sys
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

from qts.engine.event_loop import BacktestEngine
from qts.strategy.builtin.ashare_swing import AshareSwingStrategy
from qts.visualization.equity import plot_equity_with_drawdown
from qts.visualization.dashboard import plot_dashboard
from qts.visualization.monthly import plot_monthly_heatmap

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 生成带趋势结构的模拟数据
# ============================================================
np.random.seed(123)
dates = pd.date_range('2021-01-04', '2023-12-29', freq='B')
n = len(dates)


def make_trending_stock(start_price, trends):
    """生成有趋势段的数据: trends = [(start_idx, end_idx, drift, vol), ...]"""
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

    # 填充未定义段
    for i in range(1, n):
        if segment[i] == 0:
            close[i] = close[i - 1] * (1 + np.random.randn() * 0.01)

    close = np.maximum(close, start_price * 0.3)
    return close


def make_ohlcv(dates, close_array, base_vol=200000):
    """从收盘价生成完整OHLCV"""
    n = len(close_array)
    daily_ret = np.zeros(n)
    daily_ret[1:] = close_array[1:] / close_array[:-1] - 1

    open_px = np.zeros(n)
    high_px = np.zeros(n)
    low_px = np.zeros(n)
    volume = np.zeros(n)

    for i in range(n):
        gap = close_array[i] * abs(np.random.randn()) * 0.005
        if i == 0:
            open_px[i] = close_array[i] * (1 + np.random.randn() * 0.003)
        else:
            open_px[i] = close_array[i - 1] * (1 + np.random.randn() * 0.005)

        high_px[i] = max(open_px[i], close_array[i]) + abs(np.random.randn() * close_array[i] * 0.008)
        low_px[i] = min(open_px[i], close_array[i]) - abs(np.random.randn() * close_array[i] * 0.008)

        # 突破日放量
        if i > 0 and abs(daily_ret[i]) > 0.02:
            volume[i] = base_vol * (3 + np.random.rand() * 5)
        else:
            volume[i] = base_vol * (0.5 + np.random.rand())

    return pd.DataFrame({
        'date': dates,
        'open': open_px,
        'high': high_px,
        'low': low_px,
        'close': close_array,
        'volume': volume.astype(int),
        'amount': close_array * volume,
    })


# 定义趋势段: (start, end, daily_drift, daily_vol)
# stock_a 有多个上升趋势段, 中间有整理
stock_a_close = make_trending_stock(30, [
    (0, 60, 0.003, 0.012),       # 震荡蓄势
    (60, 130, 0.005, 0.010),     # 主升浪1
    (130, 170, -0.001, 0.012),   # 回调整理
    (170, 250, 0.004, 0.010),    # 主升浪2
    (250, 350, -0.002, 0.015),   # 熊市下跌
    (350, 420, 0.001, 0.013),    # 震荡
    (420, 520, 0.003, 0.011),    # 反弹浪
    (520, 650, -0.001, 0.013),   # 整理
    (650, 780, 0.002, 0.012),    # 年末反弹
])

stock_a = make_ohlcv(dates, stock_a_close, base_vol=300000)

# 沪深300: 2021涨, 2022跌, 2023震荡
index_close = make_trending_stock(5000, [
    (0, 240, 0.0008, 0.006),     # 2021 震荡上涨
    (240, 490, -0.0012, 0.008),  # 2022 下跌
    (490, 780, -0.0001, 0.007),  # 2023 震荡
])
index_data = make_ohlcv(dates, index_close, base_vol=5000000)

# stock_b: 蓝筹, 随大盘
stock_b_close = make_trending_stock(50, [
    (0, 200, 0.0015, 0.009),
    (200, 450, -0.0008, 0.010),
    (450, 780, 0.0008, 0.009),
])
stock_b = make_ohlcv(dates, stock_b_close)

print(f"数据: {n}交易日  (2021-2023)")
print(f"沪深300:  {index_close[0]:.0f} -> {index_close[-1]:.0f}")
print(f"股票A:    {stock_a_close[0]:.2f} -> {stock_a_close[-1]:.2f}")
print(f"股票B:    {stock_b_close[0]:.2f} -> {stock_b_close[-1]:.2f}")

# ============================================================
# 2. 运行回测
# ============================================================
print("\n" + "=" * 65)
print("  A股散户波段策略 v1.0.0 — 回测结果")
print("=" * 65)

engine = BacktestEngine(market='ashare', initial_cash=200_000)
engine.add_data('000300', index_data)
engine.add_data('TEST01', stock_a)
engine.add_data('TEST02', stock_b)

engine.add_strategy(
    AshareSwingStrategy,
    initial_capital=200_000,
    max_single_pct=0.30,
    max_positions=3,
    index_symbol='000300',
)

result = engine.run()
print(result.summary())

# 输出交易明细
trades = result.trades_df
if not trades.empty:
    print("\n" + "-" * 65)
    print("  交易明细:")
    print("-" * 65)
    for _, t in trades.iterrows():
        d = '买' if t['direction'] == 'BUY' else '卖'
        print(f"  {t['timestamp']}  {d}  {t['symbol']:6s}  "
              f"{t['quantity']:5d}股  @{t['price']:.2f}  "
              f"金额={t['turnover']:>10,.0f}  佣金={t['commission']:.2f}")
else:
    print("\n(无交易 — 5条买入规则在模拟数据上未同时触发)")

# ============================================================
# 3. 生成图表
# ============================================================
print("\n生成图表...")

fig1 = plot_equity_with_drawdown(
    result.equity_curve,
    title='A股散户波段策略 v1.0.0 — 净值与回撤'
)
fig1.savefig('output_swing_equity.png', dpi=150, bbox_inches='tight')

fig2 = plot_dashboard(result)
fig2.savefig('output_swing_dashboard.png', dpi=150, bbox_inches='tight')

if len(result.daily_returns) > 20:
    fig3 = plot_monthly_heatmap(result.daily_returns,
                                title='A股散户波段策略 — 月度收益')
    fig3.savefig('output_swing_monthly.png', dpi=150, bbox_inches='tight')

print("图表已保存:")
print("  output_swing_equity.png")
print("  output_swing_dashboard.png")
print("  output_swing_monthly.png")
print("\n完成!")
