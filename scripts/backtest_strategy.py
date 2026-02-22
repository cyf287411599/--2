#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
量化策略回测脚本

功能:
1. 加载训练好的模型
2. 使用测试集进行预测
3. 构建交易策略（TopK选股）
4. 计算绩效指标
5. 绘制收益率曲线和绩效分析图表
"""

import os
import sys
import yaml
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import warnings
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.font_manager import FontProperties

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath('e:\\Project\\量化2'))

from models.lgb_model import LGBModel, evaluate_predictions, calculate_ic
import qlib
from qlib.utils import init_instance_by_config

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class BacktestEngine:
    """回测引擎"""
    
    def __init__(self, config_path: str, model_path: str):
        self.config_path = config_path
        self.model_path = model_path
        self.config = self._load_config()
        self.model = None
        self.predictions = None
        self.returns = None
        
    def _load_config(self) -> dict:
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def load_model(self):
        print(f"\n加载模型: {self.model_path}")
        self.model = LGBModel.load(self.model_path)
        return self.model
    
    def _load_dataset(self, start_date: str, end_date: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        print(f"\n加载数据集 {start_date} 至 {end_date}")
        
        dataset_config = {
            "class": "DatasetH",
            "module_path": "qlib.data.dataset",
            "kwargs": {
                "handler": {
                    "class": "Alpha158",
                    "module_path": "qlib.contrib.data.handler",
                    "kwargs": {
                        "start_time": start_date,
                        "end_time": end_date,
                        "fit_start_time": start_date,
                        "fit_end_time": end_date,
                        "instruments": self.config['dataset']['instruments'],
                        "freq": self.config['dataset']['freq'],
                    }
                },
                "segments": {
                    "test": [start_date, end_date],
                }
            }
        }
        
        dataset = init_instance_by_config(dataset_config)
        X, y = dataset.prepare(segments=['test'], col_set=['feature', 'label'])
        
        X = X.reset_index(level=1, drop=True)
        y = y.reset_index(level=1, drop=True)
        
        print(f"特征数量: {len(X.columns)}")
        print(f"样本数量: {len(X)}")
        
        return X, y
    
    def run_prediction(self) -> pd.DataFrame:
        test_start = self.config['dataset']['test']['start_date']
        test_end = self.config['dataset']['test']['end_date']
        
        X_test, y_test = self._load_dataset(test_start, test_end)
        
        print("\n进行预测...")
        predictions = self.model.predict(X_test)
        
        results = pd.DataFrame({
            'prediction': predictions,
            'label': y_test.values.ravel()
        }, index=y_test.index)
        
        self.predictions = results
        
        metrics = evaluate_predictions(predictions, y_test.values.ravel())
        print("\n预测性能指标:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")
        
        return results
    
    def backtest_strategy(self, topk: int = 30, n_drop: int = 5) -> Dict:
        """
        执行回测策略
        
        Args:
            topk: 选股数量
            n_drop: 每期淘汰股票数
        
        Returns:
            回测结果字典
        """
        print("\n" + "=" * 60)
        print(f"执行回测策略 (TopK={topk})")
        print("=" * 60)
        
        if self.predictions is None:
            self.run_prediction()
        
        results = self.predictions.copy()
        
        dates = results.index.get_level_values(0).unique()
        dates = sorted(dates)
        
        portfolio_returns = []
        daily_ic_list = []
        positions_list = []
        
        for i, date in enumerate(dates):
            try:
                daily_data = results.loc[date]
                
                if isinstance(daily_data, pd.DataFrame) and len(daily_data) > topk:
                    daily_data = daily_data.sort_values('prediction', ascending=False)
                    
                    selected = daily_data.head(topk)
                    
                    daily_return = selected['label'].mean()
                    
                    ic = calculate_ic(
                        daily_data['prediction'].values,
                        daily_data['label'].values
                    )
                    
                    portfolio_returns.append({
                        'date': date,
                        'return': daily_return,
                        'ic': ic,
                        'n_stocks': len(selected)
                    })
                    
                    if not np.isnan(ic):
                        daily_ic_list.append(ic)
                    
                    positions_list.append({
                        'date': date,
                        'stocks': selected.index.tolist()
                    })
            except Exception as e:
                continue
        
        if not portfolio_returns:
            print("警告: 无法计算组合收益")
            return {}
        
        returns_df = pd.DataFrame(portfolio_returns)
        returns_df.set_index('date', inplace=True)
        
        self.returns = returns_df
        
        metrics = self._calculate_metrics(returns_df, daily_ic_list)
        
        return {
            'returns': returns_df,
            'metrics': metrics,
            'positions': positions_list,
            'daily_ic': daily_ic_list
        }
    
    def _calculate_metrics(self, returns_df: pd.DataFrame, daily_ic_list: List) -> Dict:
        """计算绩效指标"""
        print("\n计算绩效指标...")
        
        returns = returns_df['return'].values
        
        n_days = len(returns)
        total_return = (1 + returns).prod() - 1
        annual_return = (1 + total_return) ** (252 / n_days) - 1 if n_days > 0 else 0
        
        mean_return = np.mean(returns)
        std_return = np.std(returns)
        
        sharpe_ratio = mean_return / std_return * np.sqrt(252) if std_return > 0 else 0
        
        cumulative = (1 + returns).cumprod()
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = np.min(drawdown)
        
        positive_days = np.sum(returns > 0)
        win_rate = positive_days / n_days if n_days > 0 else 0
        
        mean_win = np.mean(returns[returns > 0]) if positive_days > 0 else 0
        mean_loss = np.mean(np.abs(returns[returns < 0])) if np.sum(returns < 0) > 0 else 0
        profit_loss_ratio = mean_win / mean_loss if mean_loss > 0 else 0
        
        volatility = std_return * np.sqrt(252)
        
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        sortino_ratio = mean_return / np.std(returns[returns < 0]) * np.sqrt(252) if np.std(returns[returns < 0]) > 0 else 0
        
        mean_ic = np.nanmean(daily_ic_list)
        icir = mean_ic / np.nanstd(daily_ic_list) if np.nanstd(daily_ic_list) > 0 else 0
        positive_ic_ratio = np.mean(np.array(daily_ic_list) > 0)
        
        metrics = {
            '总收益率': total_return,
            '年化收益率': annual_return,
            '夏普比率': sharpe_ratio,
            '最大回撤': max_drawdown,
            '卡玛比率': calmar_ratio,
            '索提诺比率': sortino_ratio,
            '年化波动率': volatility,
            '胜率': win_rate,
            '盈亏比': profit_loss_ratio,
            '平均IC': mean_ic,
            'ICIR': icir,
            'IC正向比例': positive_ic_ratio,
            '交易天数': n_days
        }
        
        return metrics
    
    def plot_results(self, save_dir: str = None):
        """绘制回测结果图表"""
        if self.returns is None:
            print("请先运行回测")
            return
        
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        ax1 = axes[0, 0]
        returns = self.returns['return'].values
        cumulative = (1 + returns).cumprod()
        dates = self.returns.index
        
        ax1.plot(range(len(cumulative)), cumulative, 'b-', linewidth=2, label='策略累计收益')
        ax1.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
        ax1.set_title('累计收益率曲线', fontsize=14, fontweight='bold')
        ax1.set_xlabel('交易日')
        ax1.set_ylabel('累计净值')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        ax2 = axes[0, 1]
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max * 100
        
        ax2.fill_between(range(len(drawdown)), drawdown, 0, alpha=0.3, color='red')
        ax2.plot(range(len(drawdown)), drawdown, 'r-', linewidth=1)
        ax2.set_title('回撤曲线', fontsize=14, fontweight='bold')
        ax2.set_xlabel('交易日')
        ax2.set_ylabel('回撤 (%)')
        ax2.grid(True, alpha=0.3)
        
        ax3 = axes[1, 0]
        daily_returns = returns * 100
        ax3.bar(range(len(daily_returns)), daily_returns, alpha=0.6, color=np.where(daily_returns >= 0, 'green', 'red'))
        ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax3.set_title('每日收益率分布', fontsize=14, fontweight='bold')
        ax3.set_xlabel('交易日')
        ax3.set_ylabel('收益率 (%)')
        ax3.grid(True, alpha=0.3)
        
        ax4 = axes[1, 1]
        if 'ic' in self.returns.columns:
            ic_values = self.returns['ic'].dropna().values
            ax4.hist(ic_values, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
            ax4.axvline(x=np.nanmean(ic_values), color='red', linestyle='--', linewidth=2, label=f'均值: {np.nanmean(ic_values):.4f}')
            ax4.set_title('IC分布', fontsize=14, fontweight='bold')
            ax4.set_xlabel('IC值')
            ax4.set_ylabel('频数')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_dir:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            fig_path = os.path.join(save_dir, f'backtest_results_{timestamp}.png')
            plt.savefig(fig_path, dpi=150, bbox_inches='tight')
            print(f"\n图表已保存至: {fig_path}")
        
        plt.show()
        
        self._plot_metrics_table(save_dir)
    
    def _plot_metrics_table(self, save_dir: str = None):
        """绘制绩效指标表格"""
        if self.returns is None:
            return
        
        returns = self.returns['return'].values
        daily_ic_list = self.returns['ic'].dropna().values if 'ic' in self.returns.columns else []
        
        metrics = self._calculate_metrics(self.returns, daily_ic_list)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.axis('off')
        
        table_data = [
            ['总收益率', f"{metrics['总收益率']:.2%}"],
            ['年化收益率', f"{metrics['年化收益率']:.2%}"],
            ['夏普比率', f"{metrics['夏普比率']:.4f}"],
            ['最大回撤', f"{metrics['最大回撤']:.2%}"],
            ['卡玛比率', f"{metrics['卡玛比率']:.4f}"],
            ['索提诺比率', f"{metrics['索提诺比率']:.4f}"],
            ['年化波动率', f"{metrics['年化波动率']:.2%}"],
            ['胜率', f"{metrics['胜率']:.2%}"],
            ['盈亏比', f"{metrics['盈亏比']:.4f}"],
            ['平均IC', f"{metrics['平均IC']:.4f}"],
            ['ICIR', f"{metrics['ICIR']:.4f}"],
            ['IC正向比例', f"{metrics['IC正向比例']:.2%}"],
            ['交易天数', f"{metrics['交易天数']}"],
        ]
        
        table = ax.table(
            cellText=table_data,
            colLabels=['指标', '数值'],
            loc='center',
            cellLoc='center',
            colWidths=[0.4, 0.4]
        )
        
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1.2, 1.8)
        
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor('#4472C4')
                cell.set_text_props(color='white', fontweight='bold')
            elif row % 2 == 0:
                cell.set_facecolor('#D9E2F3')
        
        plt.title('策略绩效指标汇总', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        
        if save_dir:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            fig_path = os.path.join(save_dir, f'metrics_table_{timestamp}.png')
            plt.savefig(fig_path, dpi=150, bbox_inches='tight')
            print(f"绩效表格已保存至: {fig_path}")
        
        plt.show()
        
        return metrics


def main():
    print("=" * 60)
    print("量化策略回测系统")
    print("=" * 60)
    
    try:
        provider_uri = "e:\\Project\\量化2\\data\\qlib_data"
        qlib.init(provider_uri=provider_uri)
        print(f"QLib环境初始化成功")
    except Exception as e:
        print(f"QLib环境初始化失败: {e}")
        return
    
    config_path = "e:\\Project\\量化2\\configs\\model_config.yaml"
    model_path = "e:\\Project\\量化2\\models\\saved\\lgb_model_20260222_130031.pkl"
    
    if not os.path.exists(model_path):
        print(f"模型文件不存在: {model_path}")
        print("请检查模型路径")
        return
    
    engine = BacktestEngine(config_path, model_path)
    
    engine.load_model()
    
    backtest_results = engine.backtest_strategy(topk=30)
    
    if backtest_results:
        metrics = backtest_results['metrics']
        
        print("\n" + "=" * 60)
        print("策略绩效指标")
        print("=" * 60)
        for key, value in metrics.items():
            if isinstance(value, float):
                if '率' in key or '比' in key or '回撤' in key:
                    print(f"  {key}: {value:.2%}")
                else:
                    print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")
        
        save_dir = "e:\\Project\\量化2\\backtest_results"
        engine.plot_results(save_dir)
        
        returns_df = backtest_results['returns']
        results_path = os.path.join(save_dir, f"daily_returns_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        returns_df.to_csv(results_path)
        print(f"\n每日收益数据已保存至: {results_path}")
    
    print("\n" + "=" * 60)
    print("回测完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
