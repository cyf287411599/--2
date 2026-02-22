#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据验证脚本
用于验证QLib数据的完整性和生成数据报告
"""

import os
import sys
from pathlib import Path
from datetime import datetime

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import qlib
from qlib.data import D


def main():
    """主函数"""
    print("=" * 70)
    print("QLib 数据验证报告")
    print(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # 初始化QLib
    qlib.init(provider_uri=str(PROJECT_ROOT / "data" / "qlib_data"))
    
    # 1. 交易日历信息
    print("\n[1] 交易日历信息")
    print("-" * 50)
    calendar = D.calendar(freq='day')
    print(f"    开始日期: {calendar[0]}")
    print(f"    结束日期: {calendar[-1]}")
    print(f"    总交易日数: {len(calendar)}")
    
    # 2. 股票池信息
    print("\n[2] 股票池信息")
    print("-" * 50)
    markets = ['csi300', 'csi500', 'csi100', 'all']
    for market in markets:
        try:
            instruments = D.instruments(market=market)
            print(f"    {market}: {len(instruments)} 只股票")
        except Exception as e:
            print(f"    {market}: 获取失败 - {e}")
    
    # 3. 数据字段信息
    print("\n[3] 数据字段信息")
    print("-" * 50)
    # 查看一个股票的数据文件
    features_dir = PROJECT_ROOT / "data" / "qlib_data" / "features"
    sample_stock = list(features_dir.iterdir())[0]
    if sample_stock.is_dir():
        fields = [f.stem.replace('.day', '') for f in sample_stock.iterdir() if f.suffix == '.bin']
        print(f"    可用字段: {', '.join(sorted(fields))}")
    
    # 4. 数据样本测试
    print("\n[4] 数据样本测试")
    print("-" * 50)
    try:
        # 读取一只股票的数据
        df = D.features(
            instruments="sh600000",
            fields=["$open", "$close", "$high", "$low", "$volume"],
            start_time="2020-01-01",
            end_time="2020-01-10",
            freq="day"
        )
        if df is not None and not df.empty:
            print("    数据读取成功!")
            print(f"\n{df.head()}")
        else:
            print("    数据读取返回空数据")
    except Exception as e:
        print(f"    数据读取失败: {e}")
    
    # 5. 数据文件统计
    print("\n[5] 数据文件统计")
    print("-" * 50)
    features_dir = PROJECT_ROOT / "data" / "qlib_data" / "features"
    stock_count = len([d for d in features_dir.iterdir() if d.is_dir()])
    print(f"    股票数量: {stock_count}")
    
    # 计算数据目录大小
    total_size = sum(f.stat().st_size for f in features_dir.rglob('*') if f.is_file())
    print(f"    数据大小: {total_size / (1024**3):.2f} GB")
    
    # 6. 配置文件路径
    print("\n[6] 配置文件路径")
    print("-" * 50)
    config_files = [
        PROJECT_ROOT / "configs" / "qlib_init.yaml",
        PROJECT_ROOT / "configs" / "data_config.yaml",
    ]
    for config_file in config_files:
        if config_file.exists():
            print(f"    {config_file}")
    
    print("\n" + "=" * 70)
    print("数据验证完成!")
    print("=" * 70)


if __name__ == "__main__":
    main()
