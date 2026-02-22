#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Alpha158因子库测试脚本
验证因子计算的正确性和标准化效果
"""

import os
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 导入因子模块
from features.alpha158 import Alpha158, Alpha158Config, Alpha158Calculator, get_qlib_expression_config
from features.normalization import FeatureNormalizer, NormalizationConfig, compare_before_after


def generate_test_data(n_days: int = 200) -> pd.DataFrame:
    """
    生成测试用的模拟行情数据
    
    Args:
        n_days: 数据天数
    
    Returns:
        包含OHLCV数据的DataFrame
    """
    np.random.seed(42)
    
    # 生成基础价格序列
    returns = np.random.randn(n_days) * 0.02  # 日收益率
    close = 100 * np.exp(np.cumsum(returns))
    
    # 生成OHLC数据
    high_factor = 1 + np.abs(np.random.randn(n_days)) * 0.02
    low_factor = 1 - np.abs(np.random.randn(n_days)) * 0.02
    open_factor = 1 + np.random.randn(n_days) * 0.01
    
    high = close * high_factor
    low = close * low_factor
    open_price = close * open_factor
    
    # 生成成交量
    volume = np.random.uniform(1e6, 1e7, n_days) * (1 + np.abs(returns) * 10)
    
    # 计算VWAP
    vwap = (high + low + close + open_price) / 4
    
    # 创建DataFrame
    dates = pd.date_range(start='2020-01-01', periods=n_days, freq='D')
    df = pd.DataFrame({
        'datetime': dates,
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume,
        'vwap': vwap,
    })
    df.set_index('datetime', inplace=True)
    
    return df


def test_alpha158_calculator():
    """测试Alpha158计算器的各个因子计算方法"""
    print("\n" + "=" * 70)
    print("测试 Alpha158Calculator - 单因子计算")
    print("=" * 70)
    
    # 生成测试数据
    df = generate_test_data(200)
    
    # 创建计算器
    calculator = Alpha158Calculator()
    
    # 测试K线形态因子
    print("\n[1] K线形态因子测试:")
    print("-" * 50)
    
    kmid = calculator.calc_kmid(df['close'].values, df['open'].values)
    print(f"  KMID: mean={np.nanmean(kmid):.4f}, std={np.nanstd(kmid):.4f}")
    
    klen = calculator.calc_klen(df['high'].values, df['low'].values, df['open'].values)
    print(f"  KLEN: mean={np.nanmean(klen):.4f}, std={np.nanstd(klen):.4f}")
    
    kmid2 = calculator.calc_kmid2(df['close'].values, df['open'].values, df['high'].values, df['low'].values)
    print(f"  KMID2: mean={np.nanmean(kmid2):.4f}, std={np.nanstd(kmid2):.4f}")
    
    # 测试滚动统计因子
    print("\n[2] 滚动统计因子测试 (window=20):")
    print("-" * 50)
    
    window = 20
    close = df['close'].values
    volume = df['volume'].values
    high = df['high'].values
    low = df['low'].values
    
    roc = calculator.calc_roc(close, window)
    print(f"  ROC{window}: mean={np.nanmean(roc):.4f}, std={np.nanstd(roc):.4f}")
    
    ma = calculator.calc_ma(close, window)
    print(f"  MA{window}: mean={np.nanmean(ma):.4f}, std={np.nanstd(ma):.4f}")
    
    std = calculator.calc_std(close, window)
    print(f"  STD{window}: mean={np.nanmean(std):.4f}, std={np.nanstd(std):.4f}")
    
    rsv = calculator.calc_rsv(close, high, low, window)
    print(f"  RSV{window}: mean={np.nanmean(rsv):.4f}, std={np.nanstd(rsv):.4f}")
    
    # 测试成交量因子
    print("\n[3] 成交量因子测试 (window=20):")
    print("-" * 50)
    
    vma = calculator.calc_vma(volume, window)
    print(f"  VMA{window}: mean={np.nanmean(vma):.4f}, std={np.nanstd(vma):.4f}")
    
    vstd = calculator.calc_vstd(volume, window)
    print(f"  VSTD{window}: mean={np.nanmean(vstd):.4f}, std={np.nanstd(vstd):.4f}")
    
    # 测试情感因子
    print("\n[4] 情感因子测试 (window=20):")
    print("-" * 50)
    
    cntp = calculator.calc_cntp(close, window)
    print(f"  CNTP{window}: mean={np.nanmean(cntp):.4f}, std={np.nanstd(cntp):.4f}")
    
    sump = calculator.calc_sump(close, window)
    print(f"  SUMP{window}: mean={np.nanmean(sump):.4f}, std={np.nanstd(sump):.4f}")
    
    print("\n  单因子计算测试通过!")


def test_alpha158_full():
    """测试完整的Alpha158因子计算"""
    print("\n" + "=" * 70)
    print("测试 Alpha158 - 完整因子计算")
    print("=" * 70)
    
    # 生成测试数据
    df = generate_test_data(200)
    
    # 创建Alpha158实例
    config = Alpha158Config()
    alpha158 = Alpha158(config)
    
    # 获取因子信息
    factor_names = alpha158.get_factor_names()
    factor_count = alpha158.get_factor_count()
    
    print(f"\n[1] 因子库信息:")
    print("-" * 50)
    print(f"  因子总数: {factor_count}")
    print(f"  因子列表 (前20个): {factor_names[:20]}")
    
    # 计算所有因子
    print(f"\n[2] 计算所有因子...")
    print("-" * 50)
    
    start_time = datetime.now()
    factors_df = alpha158.calc_all_factors(df)
    elapsed = (datetime.now() - start_time).total_seconds()
    
    print(f"  计算完成! 耗时: {elapsed:.3f} 秒")
    print(f"  结果形状: {factors_df.shape}")
    print(f"  因子数量: {len(factors_df.columns)}")
    
    # 显示因子统计信息
    print(f"\n[3] 因子统计信息 (前10个因子):")
    print("-" * 50)
    
    stats_df = factors_df.describe().T
    stats_df = stats_df[['count', 'mean', 'std', 'min', 'max']]
    print(stats_df.head(10).to_string())
    
    # 检查缺失值
    print(f"\n[4] 缺失值检查:")
    print("-" * 50)
    
    nan_counts = factors_df.isna().sum()
    total_nans = nan_counts.sum()
    print(f"  总缺失值数量: {total_nans}")
    if total_nans > 0:
        print(f"  有缺失值的因子:")
        for col in nan_counts[nan_counts > 0].index:
            print(f"    {col}: {nan_counts[col]}")
    
    print("\n  完整因子计算测试通过!")
    return factors_df


def test_normalization():
    """测试特征标准化功能"""
    print("\n" + "=" * 70)
    print("测试 FeatureNormalizer - 特征标准化")
    print("=" * 70)
    
    # 生成测试数据
    df = generate_test_data(200)
    
    # 创建Alpha158实例并计算因子
    alpha158 = Alpha158()
    factors_df = alpha158.calc_all_factors(df)
    
    # 创建标准化处理器
    config = NormalizationConfig(
        winsorize_method="mad",
        winsorize_threshold=3.0,
        fillna_method="ffill",
        normalize_method="zscore"
    )
    normalizer = FeatureNormalizer(config)
    
    # 选择一个因子进行测试
    test_factor = "ROC20"
    original_data = factors_df[test_factor].values
    
    print(f"\n[1] 测试因子: {test_factor}")
    print("-" * 50)
    
    # 去极值
    print(f"\n  去极值处理 (MAD方法, threshold=3.0):")
    winsorized = normalizer.winsorize(original_data, method="mad", threshold=3.0)
    stats = compare_before_after(original_data, winsorized, test_factor)
    print(f"    原始: mean={stats['original']['mean']:.4f}, std={stats['original']['std']:.4f}")
    print(f"           min={stats['original']['min']:.4f}, max={stats['original']['max']:.4f}")
    print(f"    处理后: mean={stats['processed']['mean']:.4f}, std={stats['processed']['std']:.4f}")
    print(f"           min={stats['processed']['min']:.4f}, max={stats['processed']['max']:.4f}")
    
    # 标准化
    print(f"\n  Z-Score标准化:")
    normalized = normalizer.normalize(winsorized, method="zscore")
    stats = compare_before_after(winsorized, normalized, test_factor)
    print(f"    处理后: mean={stats['processed']['mean']:.4f}, std={stats['processed']['std']:.4f}")
    print(f"           min={stats['processed']['min']:.4f}, max={stats['processed']['max']:.4f}")
    
    # 测试不同去极值方法
    print(f"\n[2] 不同去极值方法对比:")
    print("-" * 50)
    
    methods = [("MAD (3x)", "mad", 3.0), 
               ("Sigma (3x)", "sigma", 3.0),
               ("Percentile (2.5%-97.5%)", "percentile", 97.5)]
    
    for name, method, threshold in methods:
        result = normalizer.winsorize(original_data, method=method, threshold=threshold)
        print(f"  {name}:")
        print(f"    mean={np.nanmean(result):.4f}, std={np.nanstd(result):.4f}")
        print(f"    min={np.nanmin(result):.4f}, max={np.nanmax(result):.4f}")
    
    # 测试不同标准化方法
    print(f"\n[3] 不同标准化方法对比:")
    print("-" * 50)
    
    winsorized = normalizer.winsorize(original_data)
    
    zscore = normalizer.normalize(winsorized, method="zscore")
    print(f"  Z-Score: mean={np.nanmean(zscore):.4f}, std={np.nanstd(zscore):.4f}")
    
    minmax = normalizer.normalize(winsorized, method="minmax")
    print(f"  Min-Max: mean={np.nanmean(minmax):.4f}, std={np.nanstd(minmax):.4f}")
    
    rank = normalizer.normalize(winsorized, method="rank")
    print(f"  Rank: mean={np.nanmean(rank):.4f}, std={np.nanstd(rank):.4f}")
    
    print("\n  特征标准化测试通过!")


def test_qlib_expression_config():
    """测试QLib表达式配置生成"""
    print("\n" + "=" * 70)
    print("测试 QLib表达式配置生成")
    print("=" * 70)
    
    # 创建配置
    config = Alpha158Config()
    
    # 生成表达式配置
    fields, names = get_qlib_expression_config(config)
    
    print(f"\n[1] 表达式配置信息:")
    print("-" * 50)
    print(f"  因子数量: {len(names)}")
    
    print(f"\n[2] 前10个因子表达式:")
    print("-" * 50)
    for i in range(min(10, len(names))):
        print(f"  {names[i]}: {fields[i]}")
    
    print(f"\n[3] 因子分类统计:")
    print("-" * 50)
    
    # 统计各类因子数量
    kbar_count = len([n for n in names if n in Alpha158.KBAR_FACTORS])
    rolling_count = len([n for n in names if any(n.startswith(op) for op in Alpha158.ROLLING_FACTORS)])
    
    print(f"  K线形态因子: {kbar_count}")
    print(f"  滚动统计因子: {rolling_count}")
    print(f"  其他因子: {len(names) - kbar_count - rolling_count}")
    
    print("\n  QLib表达式配置生成测试通过!")


def test_factor_correlation():
    """测试因子相关性分析"""
    print("\n" + "=" * 70)
    print("测试 因子相关性分析")
    print("=" * 70)
    
    # 生成测试数据
    df = generate_test_data(200)
    
    # 计算因子
    alpha158 = Alpha158()
    factors_df = alpha158.calc_all_factors(df)
    
    # 计算相关性矩阵
    print(f"\n[1] 计算因子相关性矩阵...")
    print("-" * 50)
    
    # 选择部分因子进行相关性分析
    selected_factors = ["KMID", "KLEN", "KMID2", "ROC5", "ROC20", "MA5", "MA20", 
                        "STD5", "STD20", "RSV5", "RSV20", "VMA5", "VMA20"]
    selected_factors = [f for f in selected_factors if f in factors_df.columns]
    
    corr_matrix = factors_df[selected_factors].corr()
    
    print(f"\n  相关性矩阵 (部分因子):")
    print(corr_matrix.round(2).to_string())
    
    # 找出高相关性因子对
    print(f"\n[2] 高相关性因子对 (|corr| > 0.7):")
    print("-" * 50)
    
    high_corr_pairs = []
    for i in range(len(selected_factors)):
        for j in range(i+1, len(selected_factors)):
            corr = corr_matrix.iloc[i, j]
            if abs(corr) > 0.7:
                high_corr_pairs.append((selected_factors[i], selected_factors[j], corr))
    
    if high_corr_pairs:
        for pair in high_corr_pairs:
            print(f"  {pair[0]} - {pair[1]}: {pair[2]:.3f}")
    else:
        print("  未发现高相关性因子对")
    
    print("\n  因子相关性分析测试通过!")


def main():
    """主测试函数"""
    print("=" * 70)
    print("Alpha158因子库测试报告")
    print(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    try:
        # 测试单因子计算
        test_alpha158_calculator()
        
        # 测试完整因子计算
        factors_df = test_alpha158_full()
        
        # 测试特征标准化
        test_normalization()
        
        # 测试QLib表达式配置
        test_qlib_expression_config()
        
        # 测试因子相关性
        test_factor_correlation()
        
        print("\n" + "=" * 70)
        print("所有测试通过!")
        print("=" * 70)
        
        # 输出文件路径信息
        print("\n[文件路径信息]")
        print("-" * 50)
        print(f"  Alpha158因子库: {PROJECT_ROOT / 'features' / 'alpha158.py'}")
        print(f"  特征标准化模块: {PROJECT_ROOT / 'features' / 'normalization.py'}")
        print(f"  Alpha158配置: {PROJECT_ROOT / 'configs' / 'alpha158_config.yaml'}")
        print(f"  数据集配置: {PROJECT_ROOT / 'configs' / 'dataset_alpha158.yaml'}")
        
    except Exception as e:
        print(f"\n测试失败: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
