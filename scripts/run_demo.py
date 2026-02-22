#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
项目演示脚本
展示量化增强策略的核心功能
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def print_section(title):
    """打印分节标题"""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def demo_alpha158_factors():
    """演示Alpha158因子计算"""
    print_section("1. Alpha158因子库演示")
    
    from features.alpha158 import Alpha158
    
    # 创建Alpha158实例
    alpha158 = Alpha158()
    
    # 生成模拟数据
    np.random.seed(42)
    n_days = 100
    dates = pd.date_range(start='2023-01-01', periods=n_days, freq='B')
    
    # 模拟OHLCV数据
    close = 20 + np.cumsum(np.random.randn(n_days) * 0.5)
    open_price = close + np.random.randn(n_days) * 0.2
    high = np.maximum(close, open_price) + np.random.rand(n_days) * 0.3
    low = np.minimum(close, open_price) - np.random.rand(n_days) * 0.3
    volume = np.random.uniform(1e6, 1e7, n_days)
    
    price_data = pd.DataFrame({
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    }, index=dates)
    
    # 计算因子
    factors_df = alpha158.calc_all_factors(price_data)
    
    print(f"计算完成!")
    print(f"因子数量: {len(factors_df.columns)}")
    print(f"样本数: {len(factors_df)}")
    print(f"\n因子列表 (前20个):")
    for i, col in enumerate(factors_df.columns[:20]):
        print(f"  {i+1}. {col}")
    
    return factors_df


def demo_financial_factors():
    """演示财务因子计算"""
    print_section("2. 财务因子库演示")
    
    from features.financial_factors import FinancialFactors, FinancialFactorsConfig, generate_sample_financial_data
    
    # 生成测试数据
    financial_data = generate_sample_financial_data(20)
    
    # 创建财务因子实例
    config = FinancialFactorsConfig()
    financial_factors = FinancialFactors(config)
    
    # 计算所有因子
    factors_df = financial_factors.calc_all_factors(financial_data)
    
    print(f"计算完成!")
    print(f"因子数量: {len(factors_df.columns)}")
    print(f"\n因子分类:")
    print(f"  - 盈利质量因子: {len(financial_factors.PROFIT_QUALITY_FACTORS)} 个")
    print(f"  - 成长因子: {len(financial_factors.GROWTH_FACTORS)} 个")
    print(f"  - 估值因子: {len(financial_factors.VALUATION_FACTORS)} 个")
    print(f"  - 运营效率因子: {len(financial_factors.OPERATION_FACTORS)} 个")
    print(f"  - 财务健康因子: {len(financial_factors.FINANCIAL_HEALTH_FACTORS)} 个")
    
    print(f"\n因子统计 (前10个):")
    stats = factors_df.describe().T[['mean', 'std', 'min', 'max']].head(10)
    print(stats.to_string())
    
    return factors_df


def demo_alternative_factors():
    """演示另类因子计算"""
    print_section("3. 另类因子库演示")
    
    from features.alternative_factors import AlternativeFactors, AlternativeFactorsConfig, generate_sample_alternative_data
    
    # 生成测试数据
    alternative_data = generate_sample_alternative_data(250)
    
    # 创建另类因子实例
    config = AlternativeFactorsConfig()
    alternative_factors = AlternativeFactors(config)
    
    # 计算所有因子
    factors_df = alternative_factors.calc_all_factors(alternative_data)
    
    print(f"计算完成!")
    print(f"因子数量: {len(factors_df.columns)}")
    print(f"\n因子分类:")
    print(f"  - 舆情情感因子: {len(alternative_factors.SENTIMENT_FACTORS)} 类")
    print(f"  - 产业链因子: {len(alternative_factors.INDUSTRY_CHAIN_FACTORS)} 个")
    print(f"  - 分析师因子: {len(alternative_factors.ANALYST_FACTORS)} 个")
    print(f"  - 机构行为因子: {len(alternative_factors.INSTITUTION_FACTORS)} 个")
    print(f"  - 市场微观结构因子: {len(alternative_factors.MICROSTRUCTURE_FACTORS)} 个")
    
    return factors_df


def demo_feature_fusion():
    """演示特征融合与降维"""
    print_section("4. 特征融合与降维演示")
    
    from features.feature_fusion import FeatureFusion, FeatureFusionConfig, generate_sample_features
    
    # 生成测试数据
    alpha158_df, financial_df, alternative_df = generate_sample_features(500)
    
    print(f"输入数据:")
    print(f"  Alpha158因子: {alpha158_df.shape[1]} 个")
    print(f"  财务因子: {financial_df.shape[1]} 个")
    print(f"  另类因子: {alternative_df.shape[1]} 个")
    
    # 创建特征融合器
    config = FeatureFusionConfig(
        correlation_threshold=0.9,
        vif_threshold=10.0,
        top_k_features=100
    )
    fusion = FeatureFusion(config)
    
    # 执行特征处理
    processed_df = fusion.process_features(
        alpha158_df=alpha158_df,
        financial_df=financial_df,
        alternative_df=alternative_df
    )
    
    print(f"\n输出结果:")
    print(f"  最终特征数: {len(processed_df.columns)} 个")
    print(f"  被移除特征数: {len(fusion.removed_features)} 个")
    
    return processed_df


def demo_model_training():
    """演示模型训练"""
    print_section("5. LightGBM模型训练演示")
    
    from models.lgb_model import LGBModel, LGBModelConfig
    
    # 生成模拟训练数据
    np.random.seed(42)
    n_samples = 1000
    n_features = 100
    
    X_train = np.random.randn(n_samples, n_features)
    y_train = np.random.randn(n_samples)
    X_val = np.random.randn(200, n_features)
    y_val = np.random.randn(200)
    
    feature_names = [f"feature_{i}" for i in range(n_features)]
    
    # 创建模型配置
    config = LGBModelConfig(
        objective='regression',
        metric='mse',
        num_leaves=31,
        max_depth=6,
        learning_rate=0.05,
        n_estimators=100,
        verbose=-1
    )
    
    # 训练模型
    model = LGBModel(config)
    model.fit(
        pd.DataFrame(X_train, columns=feature_names),
        pd.Series(y_train),
        pd.DataFrame(X_val, columns=feature_names),
        pd.Series(y_val)
    )
    
    print(f"模型训练完成!")
    print(f"\n模型信息:")
    model_info = model.get_model_info()
    for key, value in model_info.items():
        print(f"  {key}: {value}")
    
    # 特征重要性
    print(f"\nTop 10 重要特征:")
    importance_df = model.get_feature_importance(top_n=10)
    for i, row in importance_df.iterrows():
        print(f"  {i+1}. {row['feature']}: {row['importance']:.4f}")
    
    return model


def demo_portfolio_optimization():
    """演示组合优化"""
    print_section("6. 组合优化演示")
    
    from models.portfolio_optimizer import PortfolioConfig, PortfolioOptimizer
    
    # 创建配置
    config = PortfolioConfig(
        allocation_method="equal_weight",
        max_position=0.05,
        commission_rate=0.0003,
        stamp_duty_rate=0.001,
        slippage_rate=0.002
    )
    
    optimizer = PortfolioOptimizer(config)
    
    # 模拟信号
    np.random.seed(42)
    n_assets = 50
    signals = pd.Series(np.random.randn(n_assets), 
                       index=[f"SH{600000+i:06d}" for i in range(n_assets)])
    
    # 计算权重
    weights = optimizer.optimize(signals.values)
    
    print(f"组合优化完成!")
    print(f"\n配置信息:")
    print(f"  分配策略: {config.allocation_method}")
    print(f"  单股最大仓位: {config.max_position:.2%}")
    print(f"  手续费率: {config.commission_rate:.4%}")
    print(f"  印花税率: {config.stamp_duty_rate:.4%}")
    print(f"  滑点率: {config.slippage_rate:.4%}")
    
    print(f"\n权重分布:")
    print(f"  最大权重: {weights.max():.4f}")
    print(f"  最小权重: {weights.min():.4f}")
    print(f"  权重和: {weights.sum():.4f}")
    
    # 计算交易成本
    current_weights = np.zeros(n_assets)
    trade_value = np.abs(weights - current_weights).sum() * 1000000  # 假设100万资金
    buy_value = trade_value / 2
    sell_value = trade_value / 2
    
    total_cost = optimizer.cost_calculator.calculate_total_cost(buy_value, sell_value)
    print(f"\n交易成本估算 (100万资金):")
    print(f"  交易金额: {trade_value:,.0f}")
    print(f"  总交易成本: {total_cost:,.2f}")
    print(f"  成本占比: {total_cost/trade_value:.4%}")
    
    return weights


def demo_backtest_report():
    """演示回测报告生成"""
    print_section("7. 回测报告生成演示")
    
    from scripts.generate_report import BacktestReporter, generate_sample_portfolio_values
    
    # 生成样本数据
    portfolio_values, benchmark_values = generate_sample_portfolio_values(500)
    
    # 创建报告生成器
    reporter = BacktestReporter("reports")
    reporter.load_backtest_results(portfolio_values, benchmark_values)
    
    # 计算绩效指标
    metrics = reporter.calculate_performance_metrics()
    
    print(f"绩效指标:")
    print("-" * 50)
    key_metrics = ['total_return', 'annual_return', 'annual_volatility', 
                   'sharpe_ratio', 'max_drawdown', 'win_rate']
    for key in key_metrics:
        if key in metrics:
            value = metrics[key]
            if 'return' in key or 'drawdown' in key or 'rate' in key:
                print(f"  {key}: {value:.2%}")
            else:
                print(f"  {key}: {value:.4f}")
    
    # 生成报告
    report_path = reporter.generate_html_report("量化增强策略回测报告")
    print(f"\n报告已生成: {report_path}")
    
    return metrics


def main():
    """主函数"""
    print("=" * 60)
    print("Project Alpha-Boost 量化增强策略演示")
    print("=" * 60)
    print(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # 1. Alpha158因子
        alpha158_df = demo_alpha158_factors()
        
        # 2. 财务因子
        financial_df = demo_financial_factors()
        
        # 3. 另类因子
        alternative_df = demo_alternative_factors()
        
        # 4. 特征融合
        processed_df = demo_feature_fusion()
        
        # 5. 模型训练
        model = demo_model_training()
        
        # 6. 组合优化
        weights = demo_portfolio_optimization()
        
        # 7. 回测报告
        metrics = demo_backtest_report()
        
        print("\n" + "=" * 60)
        print("演示完成!")
        print("=" * 60)
        print("\n项目功能总结:")
        print("  ✓ Alpha158因子库 (158个量价因子)")
        print("  ✓ 财务因子库 (30+个基本面因子)")
        print("  ✓ 另类因子库 (42个另类数据因子)")
        print("  ✓ 特征融合与降维")
        print("  ✓ LightGBM模型训练")
        print("  ✓ 组合优化与交易成本模拟")
        print("  ✓ 回测报告生成")
        
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
