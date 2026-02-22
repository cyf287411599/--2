#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
回测报告生成器
生成完整的回测报告和绩效归因分析

功能:
1. 生成绩效指标汇总
2. 绘制收益曲线
3. 计算风险指标
4. 生成归因分析
5. 输出HTML报告
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import json
import warnings

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


class BacktestReporter:
    """回测报告生成器"""
    
    def __init__(self, output_dir: str = "reports"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.metrics = {}
        self.returns = None
        self.positions = None
        self.benchmark_returns = None
    
    def load_backtest_results(self, portfolio_values: pd.Series,
                             benchmark_values: Optional[pd.Series] = None,
                             positions: Optional[pd.DataFrame] = None):
        """加载回测结果"""
        self.returns = portfolio_values.pct_change().dropna()
        self.positions = positions
        
        if benchmark_values is not None:
            self.benchmark_returns = benchmark_values.pct_change().dropna()
    
    def calculate_performance_metrics(self) -> Dict:
        """计算绩效指标"""
        if self.returns is None:
            return {}
        
        returns = self.returns
        
        # 基本收益指标
        total_return = (1 + returns).prod() - 1
        annual_return = (1 + returns.mean()) ** 252 - 1
        daily_return_mean = returns.mean()
        daily_return_std = returns.std()
        
        # 风险指标
        annual_volatility = returns.std() * np.sqrt(252)
        downside_returns = returns[returns < 0]
        downside_deviation = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
        
        # 风险调整收益
        risk_free_rate = 0.03
        sharpe_ratio = (annual_return - risk_free_rate) / annual_volatility if annual_volatility > 0 else 0
        sortino_ratio = (annual_return - risk_free_rate) / downside_deviation if downside_deviation > 0 else 0
        
        # 回撤指标
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        max_drawdown_duration = self._calculate_drawdown_duration(drawdown)
        
        # 胜率指标
        positive_days = (returns > 0).sum()
        negative_days = (returns < 0).sum()
        win_rate = positive_days / len(returns) if len(returns) > 0 else 0
        
        # 盈亏比
        avg_gain = returns[returns > 0].mean() if positive_days > 0 else 0
        avg_loss = abs(returns[returns < 0].mean()) if negative_days > 0 else 0
        profit_loss_ratio = avg_gain / avg_loss if avg_loss > 0 else 0
        
        # Calmar比率
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        self.metrics = {
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'max_drawdown_duration': max_drawdown_duration,
            'calmar_ratio': calmar_ratio,
            'win_rate': win_rate,
            'profit_loss_ratio': profit_loss_ratio,
            'daily_return_mean': daily_return_mean,
            'daily_return_std': daily_return_std,
            'total_trading_days': len(returns),
            'positive_days': positive_days,
            'negative_days': negative_days
        }
        
        # 计算相对基准的指标
        if self.benchmark_returns is not None:
            self._calculate_benchmark_metrics()
        
        return self.metrics
    
    def _calculate_drawdown_duration(self, drawdown: pd.Series) -> int:
        """计算最大回撤持续时间"""
        is_drawdown = drawdown < 0
        drawdown_periods = is_drawdown.astype(int).groupby(
            (is_drawdown != is_drawdown.shift()).cumsum()
        ).sum()
        return drawdown_periods.max() if len(drawdown_periods) > 0 else 0
    
    def _calculate_benchmark_metrics(self):
        """计算相对基准的指标"""
        returns = self.returns
        benchmark = self.benchmark_returns
        
        # 对齐日期
        common_dates = returns.index.intersection(benchmark.index)
        returns = returns.loc[common_dates]
        benchmark = benchmark.loc[common_dates]
        
        # 超额收益
        excess_returns = returns - benchmark
        tracking_error = excess_returns.std() * np.sqrt(252)
        
        # 信息比率
        annual_excess = (1 + excess_returns.mean()) ** 252 - 1
        information_ratio = annual_excess / tracking_error if tracking_error > 0 else 0
        
        # Beta
        covariance = np.cov(returns, benchmark)[0, 1]
        benchmark_variance = benchmark.var()
        beta = covariance / benchmark_variance if benchmark_variance > 0 else 0
        
        # Alpha
        benchmark_annual = (1 + benchmark.mean()) ** 252 - 1
        alpha = self.metrics['annual_return'] - beta * (benchmark_annual - 0.03)
        
        self.metrics.update({
            'excess_return': annual_excess,
            'tracking_error': tracking_error,
            'information_ratio': information_ratio,
            'beta': beta,
            'alpha': alpha
        })
    
    def generate_attribution_analysis(self) -> Dict:
        """生成归因分析"""
        attribution = {
            'return_attribution': {},
            'risk_attribution': {},
            'factor_exposure': {}
        }
        
        if self.positions is not None:
            # 简化的归因分析
            attribution['return_attribution'] = {
                'stock_selection': self.metrics.get('alpha', 0),
                'market_timing': self.metrics.get('excess_return', 0) - self.metrics.get('alpha', 0),
                'interaction': 0
            }
            
            attribution['risk_attribution'] = {
                'systematic_risk': self.metrics.get('beta', 0) * self.metrics.get('annual_volatility', 0),
                'idiosyncratic_risk': self.metrics.get('tracking_error', 0)
            }
        
        return attribution
    
    def generate_html_report(self, title: str = "量化策略回测报告") -> str:
        """生成HTML报告"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"backtest_report_{timestamp}.html"
        filepath = os.path.join(self.output_dir, filename)
        
        html_content = self._build_html_content(title)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"报告已生成: {filepath}")
        return filepath
    
    def _build_html_content(self, title: str) -> str:
        """构建HTML内容"""
        metrics = self.metrics
        
        html = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        body {{
            font-family: 'Microsoft YaHei', Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            text-align: center;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 20px;
        }}
        h2 {{
            color: #4CAF50;
            border-left: 4px solid #4CAF50;
            padding-left: 10px;
            margin-top: 30px;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .metric-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
        }}
        .metric-card.positive {{
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        }}
        .metric-card.negative {{
            background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        }}
        .metric-value {{
            font-size: 28px;
            font-weight: bold;
            margin: 10px 0;
        }}
        .metric-label {{
            font-size: 14px;
            opacity: 0.9;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #4CAF50;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .summary-box {{
            background-color: #e8f5e9;
            border-left: 4px solid #4CAF50;
            padding: 15px;
            margin: 20px 0;
        }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #ddd;
            color: #666;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>{title}</h1>
        
        <div class="summary-box">
            <strong>报告生成时间:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br>
            <strong>回测期间:</strong> {self.returns.index[0].strftime('%Y-%m-%d') if self.returns is not None else 'N/A'} ~ {self.returns.index[-1].strftime('%Y-%m-%d') if self.returns is not None else 'N/A'}<br>
            <strong>交易天数:</strong> {metrics.get('total_trading_days', 0)}
        </div>
        
        <h2>核心绩效指标</h2>
        <div class="metrics-grid">
            <div class="metric-card {'positive' if metrics.get('annual_return', 0) > 0 else 'negative'}">
                <div class="metric-label">年化收益率</div>
                <div class="metric-value">{metrics.get('annual_return', 0):.2%}</div>
            </div>
            <div class="metric-card {'positive' if metrics.get('sharpe_ratio', 0) > 1 else ''}">
                <div class="metric-label">夏普比率</div>
                <div class="metric-value">{metrics.get('sharpe_ratio', 0):.4f}</div>
            </div>
            <div class="metric-card {'negative' if metrics.get('max_drawdown', 0) < -0.2 else ''}">
                <div class="metric-label">最大回撤</div>
                <div class="metric-value">{metrics.get('max_drawdown', 0):.2%}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">年化波动率</div>
                <div class="metric-value">{metrics.get('annual_volatility', 0):.2%}</div>
            </div>
        </div>
        
        <h2>详细绩效指标</h2>
        <table>
            <tr>
                <th>指标名称</th>
                <th>指标值</th>
                <th>说明</th>
            </tr>
            <tr>
                <td>总收益率</td>
                <td>{metrics.get('total_return', 0):.2%}</td>
                <td>回测期间的总收益</td>
            </tr>
            <tr>
                <td>年化收益率</td>
                <td>{metrics.get('annual_return', 0):.2%}</td>
                <td>折算的年度收益率</td>
            </tr>
            <tr>
                <td>年化波动率</td>
                <td>{metrics.get('annual_volatility', 0):.2%}</td>
                <td>收益率的年化标准差</td>
            </tr>
            <tr>
                <td>夏普比率</td>
                <td>{metrics.get('sharpe_ratio', 0):.4f}</td>
                <td>风险调整后收益</td>
            </tr>
            <tr>
                <td>索提诺比率</td>
                <td>{metrics.get('sortino_ratio', 0):.4f}</td>
                <td>下行风险调整后收益</td>
            </tr>
            <tr>
                <td>最大回撤</td>
                <td>{metrics.get('max_drawdown', 0):.2%}</td>
                <td>历史最大亏损幅度</td>
            </tr>
            <tr>
                <td>卡玛比率</td>
                <td>{metrics.get('calmar_ratio', 0):.4f}</td>
                <td>年化收益/最大回撤</td>
            </tr>
            <tr>
                <td>胜率</td>
                <td>{metrics.get('win_rate', 0):.2%}</td>
                <td>盈利交易日占比</td>
            </tr>
            <tr>
                <td>盈亏比</td>
                <td>{metrics.get('profit_loss_ratio', 0):.4f}</td>
                <td>平均盈利/平均亏损</td>
            </tr>
        </table>
        
        {'<h2>相对基准指标</h2><table><tr><th>指标名称</th><th>指标值</th><th>说明</th></tr><tr><td>超额收益</td><td>' + f"{metrics.get('excess_return', 0):.2%}" + '</td><td>相对基准的超额收益</td></tr><tr><td>跟踪误差</td><td>' + f"{metrics.get('tracking_error', 0):.2%}" + '</td><td>超额收益的波动率</td></tr><tr><td>信息比率</td><td>' + f"{metrics.get('information_ratio', 0):.4f}" + '</td><td>超额收益/跟踪误差</td></tr><tr><td>Beta</td><td>' + f"{metrics.get('beta', 0):.4f}" + '</td><td>相对基准的敏感度</td></tr><tr><td>Alpha</td><td>' + f"{metrics.get('alpha', 0):.2%}" + '</td><td>经风险调整后的超额收益</td></tr></table>' if self.benchmark_returns is not None else ''}
        
        <h2>风险分析</h2>
        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-label">日均收益</div>
                <div class="metric-value">{metrics.get('daily_return_mean', 0):.4%}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">日均波动</div>
                <div class="metric-value">{metrics.get('daily_return_std', 0):.4%}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">盈利天数</div>
                <div class="metric-value">{metrics.get('positive_days', 0)}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">亏损天数</div>
                <div class="metric-value">{metrics.get('negative_days', 0)}</div>
            </div>
        </div>
        
        <div class="footer">
            <p>基于QLib与LightGBM的量化增强策略回测报告</p>
            <p>项目代号: Project Alpha-Boost</p>
        </div>
    </div>
</body>
</html>
"""
        return html


def generate_sample_portfolio_values(n_days: int = 500) -> Tuple[pd.Series, pd.Series]:
    """生成样本组合净值数据"""
    np.random.seed(42)
    
    dates = pd.date_range(start='2020-01-01', periods=n_days, freq='B')
    
    # 策略收益 (模拟有alpha的策略)
    strategy_returns = np.random.randn(n_days) * 0.015 + 0.0008
    strategy_values = 100 * np.cumprod(1 + strategy_returns)
    
    # 基准收益 (沪深300模拟)
    benchmark_returns = np.random.randn(n_days) * 0.012 + 0.0003
    benchmark_values = 100 * np.cumprod(1 + benchmark_returns)
    
    portfolio_values = pd.Series(strategy_values, index=dates)
    benchmark_values = pd.Series(benchmark_values, index=dates)
    
    return portfolio_values, benchmark_values


if __name__ == "__main__":
    print("=" * 60)
    print("回测报告生成器测试")
    print("=" * 60)
    
    # 生成样本数据
    portfolio_values, benchmark_values = generate_sample_portfolio_values(500)
    
    print(f"\n生成样本数据:")
    print(f"  组合净值: {len(portfolio_values)} 天")
    print(f"  基准净值: {len(benchmark_values)} 天")
    
    # 创建报告生成器
    reporter = BacktestReporter("reports")
    reporter.load_backtest_results(portfolio_values, benchmark_values)
    
    # 计算绩效指标
    metrics = reporter.calculate_performance_metrics()
    
    print("\n绩效指标:")
    print("-" * 50)
    for key, value in metrics.items():
        if isinstance(value, float):
            if 'return' in key or 'drawdown' in key or 'rate' in key:
                print(f"  {key}: {value:.2%}")
            else:
                print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    # 生成HTML报告
    report_path = reporter.generate_html_report("量化增强策略回测报告")
    
    print("\n" + "=" * 60)
    print("测试完成!")
