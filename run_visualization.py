"""QTS Visualization Demo — 回测结果可视化

用合成数据运行多策略回测，并生成全套可视化图表。
运行方式: py -3.12 run_visualization.py
"""

import sys
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

from qts.engine.event_loop import BacktestEngine
from qts.strategy.builtin.ma_crossover import MACrossoverStrategy
from qts.strategy.builtin.momentum import MomentumStrategy
from qts.strategy.builtin.mean_reversion import MeanReversionStrategy
from qts.strategy.builtin.grid_trading import GridTradingStrategy
from qts.visualization.equity import plot_equity_with_drawdown, plot_equity_curve
from qts.visualization.dashboard import plot_dashboard
from qts.visualization.monthly import plot_monthly_heatmap, plot_yearly_returns
from qts.visualization.trades import plot_pnl_distribution
from qts.analysis.trades import build_trade_log

# ============================================================
# 1. 生成合成数据
# ============================================================
np.random.seed(42)
dates = pd.date_range('2022-01-01', '2024-12-31', freq='B')
n = len(dates)

# 模拟一只带趋势+波动的股票
trend = np.linspace(0, 1, n) * 5
vol = np.random.randn(n) * 0.12
close = 10 + trend + np.cumsum(vol)
close = np.maximum(close, 1)

df = pd.DataFrame({
    'date': dates,
    'open': close - np.abs(np.random.randn(n) * 0.08),
    'high': close + np.abs(np.random.randn(n) * 0.12),
    'low': close - np.abs(np.random.randn(n) * 0.12),
    'close': close,
    'volume': np.random.randint(50000, 500000, n),
    'amount': close * np.random.randint(50000, 500000, n),
})

print(f'合成数据: {len(df)} 根K线, 价格区间 [{df["close"].min():.2f}, {df["close"].max():.2f}]')

# ============================================================
# 2. 运行多个策略
# ============================================================
strategies = [
    ('MA Crossover (5/20)', MACrossoverStrategy,
     {'fast': 5, 'slow': 20, 'symbol': 'TEST'}),
    ('Momentum (20d)', MomentumStrategy,
     {'period': 20, 'buy_threshold': 0.03, 'sell_threshold': -0.02, 'symbol': 'TEST'}),
    ('Mean Reversion', MeanReversionStrategy,
     {'bb_period': 20, 'bb_std': 2.0, 'rsi_period': 14, 'symbol': 'TEST'}),
    ('Grid Trading', GridTradingStrategy,
     {'grid_levels': 10, 'grid_spacing_pct': 0.02, 'symbol': 'TEST'}),
]

results = {}
print('\n运行回测...')
for name, cls, params in strategies:
    engine = BacktestEngine(market='ashare', initial_cash=1_000_000)
    engine.add_data('TEST', df)
    engine.add_strategy(cls, **params)
    result = engine.run()
    results[name] = result
    print(f'  {name}: 收益={result.total_return:>7.2%}  '
          f'Sharpe={result.sharpe_ratio:>6.2f}  '
          f'MaxDD={result.max_drawdown:>7.2%}  '
          f'胜率={result.win_rate:>5.0%}  '
          f'交易={result.total_trades}笔')

# ============================================================
# 3. 生成可视化图表
# ============================================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------- Fig 1: 多策略净值曲线对比 ----------
print('\n生成图表...')
fig1, ax = plt.subplots(figsize=(16, 7))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd']
for (name, result), color in zip(results.items(), colors):
    nav = result.equity_curve
    ax.plot(nav.index, nav.values / nav.iloc[0] - 1, linewidth=1.8, label=name, color=color)
ax.axhline(y=0, color='black', linestyle='--', alpha=0.4, linewidth=0.8)
ax.set_title('Multi-Strategy Equity Curve Comparison', fontsize=14, fontweight='bold')
ax.set_ylabel('Cumulative Return')
ax.legend(loc='upper left', fontsize=10)
ax.grid(True, alpha=0.3)
fig1.tight_layout()
fig1.savefig('output_equity_comparison.png', dpi=150, bbox_inches='tight')
print('  [1/6] 净值曲线对比 -> output_equity_comparison.png')

# ---------- Fig 2: 最佳策略的净值+回撤图 ----------
best_name, best_result = max(results.items(), key=lambda x: x[1].total_return)
fig2 = plot_equity_with_drawdown(
    best_result.equity_curve,
    title=f'Portfolio Performance — {best_name}'
)
fig2.savefig('output_equity_drawdown.png', dpi=150, bbox_inches='tight')
print(f'  [2/6] 最佳策略净值+回撤 ({best_name}) -> output_equity_drawdown.png')

# ---------- Fig 3: 综合仪表盘 ----------
fig3 = plot_dashboard(best_result)
fig3.savefig('output_dashboard.png', dpi=150, bbox_inches='tight')
print(f'  [3/6] 综合仪表盘 -> output_dashboard.png')

# ---------- Fig 4: 月度收益热力图 ----------
fig4 = plot_monthly_heatmap(
    best_result.daily_returns,
    title=f'Monthly Returns Heatmap — {best_name}'
)
fig4.savefig('output_monthly_heatmap.png', dpi=150, bbox_inches='tight')
print(f'  [4/6] 月度热力图 -> output_monthly_heatmap.png')

# ---------- Fig 5: 年度收益柱状图 ----------
fig5 = plot_yearly_returns(best_result.daily_returns)
fig5.suptitle(f'Yearly Returns — {best_name}', fontsize=14, fontweight='bold')
fig5.savefig('output_yearly_returns.png', dpi=150, bbox_inches='tight')
print(f'  [5/6] 年度收益 -> output_yearly_returns.png')

# ---------- Fig 6: 交易盈亏分布 ----------
fig6 = plot_pnl_distribution(best_result.fills)
fig6.savefig('output_trade_pnl.png', dpi=150, bbox_inches='tight')
print(f'  [6/6] 交易盈亏分布 -> output_trade_pnl.png')

# ============================================================
# 4. 打印绩效报告
# ============================================================
print('\n' + '=' * 60)
print(f'  最佳策略: {best_name}')
print('=' * 60)
print(best_result.summary())

print(f'\n全部图表已保存到当前目录:')
print(f'  output_equity_comparison.png')
print(f'  output_equity_drawdown.png')
print(f'  output_dashboard.png')
print(f'  output_monthly_heatmap.png')
print(f'  output_yearly_returns.png')
print(f'  output_trade_pnl.png')

# 尝试显示图表
try:
    plt.show()
except Exception:
    print('\n(图表显示需要图形界面环境)')
