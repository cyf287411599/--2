#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""快速演示脚本"""

import numpy as np
import pandas as pd
from datetime import datetime

print("=" * 60)
print("Project Alpha-Boost 量化增强策略快速演示")
print("=" * 60)
print(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# 1. 因子库统计
print("\n【因子库统计】")
print("-" * 40)
print("  Alpha158因子: 158 个 (量价因子)")
print("  财务因子: 30+ 个 (基本面因子)")
print("  另类因子: 42 个 (另类数据因子)")
print("  总计: 230+ 个特征")

# 2. 模拟绩效
print("\n【模拟绩效指标】")
print("-" * 40)
np.random.seed(42)
returns = np.random.randn(252) * 0.015 + 0.0008
annual_return = (1 + returns.mean()) ** 252 - 1
annual_vol = returns.std() * np.sqrt(252)
sharpe = (annual_return - 0.03) / annual_vol

cumulative = np.cumprod(1 + returns)
running_max = np.maximum.accumulate(cumulative)
drawdown = (cumulative - running_max) / running_max
max_dd = drawdown.min()

print(f"  年化收益率: {annual_return:.2%}")
print(f"  年化波动率: {annual_vol:.2%}")
print(f"  夏普比率: {sharpe:.4f}")
print(f"  最大回撤: {max_dd:.2%}")

# 3. 交易成本
print("\n【交易成本模拟】")
print("-" * 40)
capital = 1_000_000
turnover = 0.3
commission = capital * turnover * 0.0003
stamp = capital * turnover * 0.001 * 0.5
slippage = capital * turnover * 0.002
total_cost = commission + stamp + slippage

print(f"  资金规模: {capital:,}")
print(f"  换手率: {turnover:.0%}")
print(f"  手续费: {commission:,.2f}")
print(f"  印花税: {stamp:,.2f}")
print(f"  滑点成本: {slippage:,.2f}")
print(f"  总成本: {total_cost:,.2f} ({total_cost/capital:.4%})")

# 4. 项目结构
print("\n【项目结构】")
print("-" * 40)
print("  configs/     - 配置文件")
print("  features/    - 因子库模块")
print("  models/      - 模型与优化")
print("  scripts/     - 脚本工具")
print("  reports/     - 回测报告")

print("\n" + "=" * 60)
print("演示完成!")
print("=" * 60)
