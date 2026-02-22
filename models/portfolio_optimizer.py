#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
组合优化模块
实现资金分配逻辑并加入交易摩擦成本

功能特性:
1. 多种资金分配策略 (等权、风险平价、均值方差优化)
2. 交易摩擦成本模拟 (印花税、滑点、手续费)
3. 仓位约束处理
4. 风险控制机制
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from scipy.optimize import minimize
import warnings

warnings.filterwarnings('ignore')


@dataclass
class PortfolioConfig:
    """组合配置类"""
    
    allocation_method: str = "equal_weight"
    max_position: float = 0.05
    min_position: float = 0.0
    max_total_position: float = 0.95
    commission_rate: float = 0.0003
    stamp_duty_rate: float = 0.001
    slippage_rate: float = 0.002
    min_trade_value: float = 1000.0
    risk_free_rate: float = 0.03


class TransactionCostCalculator:
    """交易成本计算器"""
    
    def __init__(self, config: PortfolioConfig):
        self.config = config
    
    def calculate_commission(self, trade_value: float) -> float:
        return trade_value * self.config.commission_rate
    
    def calculate_stamp_duty(self, sell_value: float) -> float:
        return sell_value * self.config.stamp_duty_rate
    
    def calculate_slippage(self, trade_value: float) -> float:
        return trade_value * self.config.slippage_rate
    
    def calculate_total_cost(self, buy_value: float, sell_value: float) -> float:
        commission = self.calculate_commission(buy_value + sell_value)
        stamp_duty = self.calculate_stamp_duty(sell_value)
        slippage = self.calculate_slippage(buy_value + sell_value)
        return commission + stamp_duty + slippage


class PortfolioOptimizer:
    """组合优化器"""
    
    def __init__(self, config: PortfolioConfig):
        self.config = config
        self.cost_calculator = TransactionCostCalculator(config)
    
    def equal_weight(self, n_assets: int) -> np.ndarray:
        return np.ones(n_assets) / n_assets
    
    def risk_parity(self, cov_matrix: np.ndarray) -> np.ndarray:
        n_assets = cov_matrix.shape[0]
        
        def risk_budget_objective(w, cov):
            port_vol = np.sqrt(np.dot(w.T, np.dot(cov, w)))
            mrc = np.dot(cov, w) / (port_vol + 1e-12)
            rc = w * mrc
            target_rc = port_vol / n_assets
            return np.sum((rc - target_rc) ** 2)
        
        w0 = np.ones(n_assets) / n_assets
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
        bounds = [(self.config.min_position, self.config.max_position) for _ in range(n_assets)]
        
        result = minimize(risk_budget_objective, w0, args=(cov_matrix,),
                         method='SLSQP', bounds=bounds, constraints=constraints)
        
        return result.x if result.success else self.equal_weight(n_assets)
    
    def mean_variance_optimization(self, expected_returns: np.ndarray, 
                                   cov_matrix: np.ndarray,
                                   risk_aversion: float = 1.0) -> np.ndarray:
        n_assets = len(expected_returns)
        
        def objective(w, ret, cov, lam):
            port_ret = np.dot(w, ret)
            port_vol = np.sqrt(np.dot(w.T, np.dot(cov, w)))
            return -port_ret + lam * port_vol
        
        w0 = np.ones(n_assets) / n_assets
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
        bounds = [(self.config.min_position, self.config.max_position) for _ in range(n_assets)]
        
        result = minimize(objective, w0, args=(expected_returns, cov_matrix, risk_aversion),
                         method='SLSQP', bounds=bounds, constraints=constraints)
        
        return result.x if result.success else self.equal_weight(n_assets)
    
    def optimize(self, signals: np.ndarray, 
                cov_matrix: Optional[np.ndarray] = None,
                current_weights: Optional[np.ndarray] = None) -> np.ndarray:
        n_assets = len(signals)
        
        if self.config.allocation_method == "equal_weight":
            weights = self.equal_weight(n_assets)
        elif self.config.allocation_method == "risk_parity" and cov_matrix is not None:
            weights = self.risk_parity(cov_matrix)
        elif self.config.allocation_method == "mean_variance" and cov_matrix is not None:
            weights = self.mean_variance_optimization(signals, cov_matrix)
        else:
            weights = self.equal_weight(n_assets)
        
        weights = np.clip(weights, self.config.min_position, self.config.max_position)
        weights = weights / weights.sum()
        
        if current_weights is not None:
            weights = self.apply_turnover_constraint(weights, current_weights)
        
        return weights
    
    def apply_turnover_constraint(self, target_weights: np.ndarray, 
                                  current_weights: np.ndarray,
                                  max_turnover: float = 0.3) -> np.ndarray:
        weight_change = target_weights - current_weights
        turnover = np.abs(weight_change).sum() / 2
        
        if turnover > max_turnover:
            scale = max_turnover / turnover
            new_weights = current_weights + weight_change * scale
            new_weights = np.clip(new_weights, 0, self.config.max_position)
            new_weights = new_weights / new_weights.sum()
            return new_weights
        
        return target_weights


class PortfolioManager:
    """组合管理器"""
    
    def __init__(self, config: PortfolioConfig):
        self.config = config
        self.optimizer = PortfolioOptimizer(config)
        self.cost_calculator = TransactionCostCalculator(config)
        self.positions: Dict[str, float] = {}
        self.cash: float = 1.0
        self.trade_history: List[Dict] = []
    
    def rebalance(self, signals: pd.Series, 
                 prices: pd.Series,
                 cov_matrix: Optional[np.ndarray] = None) -> Dict:
        symbols = signals.index.tolist()
        n_assets = len(symbols)
        
        current_weights = np.array([self.positions.get(s, 0) for s in symbols])
        if current_weights.sum() > 0:
            current_weights = current_weights / current_weights.sum()
        else:
            current_weights = np.zeros(n_assets)
        
        target_weights = self.optimizer.optimize(
            signals.values, cov_matrix, current_weights
        )
        
        trades = self._execute_rebalance(symbols, target_weights, prices)
        
        return {
            'target_weights': dict(zip(symbols, target_weights)),
            'trades': trades,
            'transaction_cost': sum(t['cost'] for t in trades)
        }
    
    def _execute_rebalance(self, symbols: List[str], 
                          target_weights: np.ndarray,
                          prices: pd.Series) -> List[Dict]:
        trades = []
        total_value = self.cash + sum(self.positions.get(s, 0) * prices.get(s, 0) for s in symbols)
        
        for i, symbol in enumerate(symbols):
            target_value = total_value * target_weights[i]
            current_value = self.positions.get(symbol, 0) * prices.get(symbol, 0)
            trade_value = target_value - current_value
            
            if abs(trade_value) < self.config.min_trade_value:
                continue
            
            price = prices.get(symbol, 0)
            if price <= 0:
                continue
            
            shares = trade_value / price
            
            if shares > 0:
                cost = self.cost_calculator.calculate_total_cost(abs(trade_value), 0)
                self.positions[symbol] = self.positions.get(symbol, 0) + shares
                self.cash -= (abs(trade_value) + cost)
                trades.append({
                    'symbol': symbol,
                    'action': 'buy',
                    'shares': shares,
                    'price': price,
                    'value': abs(trade_value),
                    'cost': cost
                })
            else:
                cost = self.cost_calculator.calculate_total_cost(0, abs(trade_value))
                self.positions[symbol] = self.positions.get(symbol, 0) + shares
                self.cash += (abs(trade_value) - cost)
                trades.append({
                    'symbol': symbol,
                    'action': 'sell',
                    'shares': abs(shares),
                    'price': price,
                    'value': abs(trade_value),
                    'cost': cost
                })
        
        self.trade_history.extend(trades)
        return trades
    
    def get_portfolio_value(self, prices: pd.Series) -> float:
        stock_value = sum(
            self.positions.get(s, 0) * prices.get(s, 0) 
            for s in self.positions
        )
        return self.cash + stock_value
    
    def get_portfolio_weights(self, prices: pd.Series) -> Dict[str, float]:
        total_value = self.get_portfolio_value(prices)
        weights = {}
        for symbol, shares in self.positions.items():
            price = prices.get(symbol, 0)
            if price > 0:
                weights[symbol] = shares * price / total_value
        return weights


class BacktestEngine:
    """回测引擎"""
    
    def __init__(self, config: PortfolioConfig):
        self.config = config
        self.portfolio_manager = PortfolioManager(config)
    
    def run_backtest(self, signals_df: pd.DataFrame,
                    prices_df: pd.DataFrame,
                    rebalance_freq: int = 5) -> pd.DataFrame:
        dates = signals_df.index.get_level_values(0).unique()
        portfolio_values = []
        
        for i, date in enumerate(dates):
            if i % rebalance_freq == 0:
                date_signals = signals_df.loc[date]
                date_prices = prices_df.loc[date]
                
                self.portfolio_manager.rebalance(
                    date_signals['signal'] if 'signal' in date_signals.columns else date_signals.iloc[:, 0],
                    date_prices['close'] if 'close' in date_prices.columns else date_prices.iloc[:, 0]
                )
            
            current_prices = prices_df.loc[date]
            portfolio_value = self.portfolio_manager.get_portfolio_value(
                current_prices['close'] if 'close' in current_prices.columns else current_prices.iloc[:, 0]
            )
            portfolio_values.append({
                'date': date,
                'portfolio_value': portfolio_value
            })
        
        return pd.DataFrame(portfolio_values).set_index('date')
    
    def calculate_performance_metrics(self, portfolio_values: pd.Series) -> Dict:
        returns = portfolio_values.pct_change().dropna()
        
        annual_return = (1 + returns.mean()) ** 252 - 1
        annual_vol = returns.std() * np.sqrt(252)
        sharpe_ratio = (annual_return - self.config.risk_free_rate) / annual_vol if annual_vol > 0 else 0
        
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        return {
            'annual_return': annual_return,
            'annual_volatility': annual_vol,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'total_return': portfolio_values.iloc[-1] / portfolio_values.iloc[0] - 1
        }


def generate_sample_backtest_data(n_days: int = 500, n_stocks: int = 50) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """生成样本回测数据"""
    np.random.seed(42)
    
    dates = pd.date_range(start='2020-01-01', periods=n_days, freq='B')
    stocks = [f"SH{600000+i:06d}" for i in range(n_stocks)]
    
    index = pd.MultiIndex.from_product([dates, stocks], names=['datetime', 'instrument'])
    
    signals = np.random.randn(len(index))
    signals_df = pd.DataFrame({'signal': signals}, index=index)
    
    prices = 20 + np.cumsum(np.random.randn(len(index)) * 0.5)
    prices_df = pd.DataFrame({'close': prices}, index=index)
    
    return signals_df, prices_df


if __name__ == "__main__":
    print("=" * 60)
    print("组合优化模块测试")
    print("=" * 60)
    
    config = PortfolioConfig()
    
    signals_df, prices_df = generate_sample_backtest_data(500, 50)
    print(f"\n生成测试数据:")
    print(f"  信号数据: {signals_df.shape}")
    print(f"  价格数据: {prices_df.shape}")
    
    engine = BacktestEngine(config)
    portfolio_df = engine.run_backtest(signals_df, prices_df, rebalance_freq=5)
    
    metrics = engine.calculate_performance_metrics(portfolio_df['portfolio_value'])
    
    print("\n回测结果:")
    print("-" * 50)
    for key, value in metrics.items():
        if 'return' in key or 'drawdown' in key:
            print(f"  {key}: {value:.2%}")
        elif 'ratio' in key:
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value:.4f}")
    
    print("\n测试完成!")
