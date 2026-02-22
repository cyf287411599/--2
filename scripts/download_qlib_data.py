#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
QLib数据下载脚本
用于初始化QLib环境并下载沪深300/中证500股票池数据
"""

import os
import sys
from pathlib import Path

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import qlib
from qlib.data import D
from qlib.tests.data import GetData
import yaml
from datetime import datetime
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """加载YAML配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def init_qlib(config_path: str = None):
    """初始化QLib"""
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "qlib_init.yaml"
    
    config = load_config(config_path)
    
    # 初始化QLib
    qlib.init(
        provider_uri=config.get('provider_uri', str(PROJECT_ROOT / "data" / "qlib_data")),
        redis=config.get('redis'),
        logging_level=config.get('logging', {}).get('level', 'INFO'),
    )
    
    logger.info(f"QLib初始化成功，数据路径: {config.get('provider_uri')}")
    return config


def download_qlib_data():
    """下载QLib内置数据"""
    logger.info("开始下载QLib内置数据...")
    
    # 数据存储路径
    target_dir = PROJECT_ROOT / "data" / "qlib_data"
    target_dir.mkdir(parents=True, exist_ok=True)
    
    # 使用QLib内置的GetData类下载数据
    gd = GetData(delete_zip_file=True)
    
    try:
        # 下载中国A股日频数据
        # 使用v2版本的最新数据
        gd.qlib_data(
            name="qlib_data",
            target_dir=str(target_dir),
            version="v2",
            interval="1d",
            region="cn",
            delete_old=True,
            exists_skip=False,
        )
        logger.info("数据下载完成")
        return True
    except Exception as e:
        logger.error(f"数据下载失败: {e}")
        return False


def verify_data():
    """验证下载的数据"""
    logger.info("开始验证数据...")
    
    # 获取交易日历
    try:
        calendar = D.calendar(freq='day')
        logger.info(f"交易日历范围: {calendar[0]} 到 {calendar[-1]}")
        logger.info(f"总交易日数: {len(calendar)}")
    except Exception as e:
        logger.warning(f"获取交易日历失败: {e}")
        return False
    
    # 获取沪深300股票列表
    try:
        instruments = D.instruments(market='csi300')
        logger.info(f"沪深300成分股数量: {len(instruments)}")
    except Exception as e:
        logger.warning(f"获取沪深300股票列表失败: {e}")
    
    # 获取中证500股票列表
    try:
        instruments = D.instruments(market='csi500')
        logger.info(f"中证500成分股数量: {len(instruments)}")
    except Exception as e:
        logger.warning(f"获取中证500股票列表失败: {e}")
    
    # 测试数据读取
    try:
        from qlib.data import D
        
        # 读取单只股票的数据
        df = D.features(
            instruments="sh600000",  # 浦发银行
            fields=["$open", "$close", "$high", "$low", "$volume"],
            start_time="2020-01-01",
            end_time="2020-01-31",
            freq="day"
        )
        
        if df is not None and not df.empty:
            logger.info(f"数据读取测试成功，样本数据:\n{df.head()}")
        else:
            logger.warning("数据读取测试返回空数据")
            
    except Exception as e:
        logger.warning(f"数据读取测试失败: {e}")
    
    logger.info("数据验证完成")
    return True


def check_data_exists():
    """检查数据是否已存在"""
    target_dir = PROJECT_ROOT / "data" / "qlib_data"
    
    # 检查关键文件是否存在
    calendars_dir = target_dir / "calendars"
    instruments_dir = target_dir / "instruments"
    features_dir = target_dir / "features"
    
    if calendars_dir.exists() and instruments_dir.exists() and features_dir.exists():
        # 检查是否有数据文件
        calendar_file = calendars_dir / "day.txt"
        if calendar_file.exists():
            logger.info("检测到数据已存在，跳过下载")
            return True
    
    return False


def get_data_info():
    """获取数据信息"""
    logger.info("=" * 60)
    logger.info("数据信息汇总")
    logger.info("=" * 60)
    
    try:
        # 交易日历信息
        calendar = D.calendar(freq='day')
        logger.info(f"交易日历范围: {calendar[0]} 到 {calendar[-1]}")
        logger.info(f"总交易日数: {len(calendar)}")
        
        # 股票池信息
        markets = ['csi300', 'csi500', 'csi100', 'all']
        for market in markets:
            try:
                instruments = D.instruments(market=market)
                logger.info(f"{market} 成分股数量: {len(instruments)}")
            except:
                pass
        
        # 数据字段
        logger.info("可用数据字段: open, close, high, low, volume, factor, etc.")
        
    except Exception as e:
        logger.warning(f"获取数据信息失败: {e}")


def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("QLib数据初始化脚本启动")
    logger.info(f"项目根目录: {PROJECT_ROOT}")
    logger.info(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)
    
    try:
        # 检查数据是否已存在
        if check_data_exists():
            logger.info("数据已存在，直接初始化QLib...")
        else:
            # 下载数据
            success = download_qlib_data()
            if not success:
                logger.error("数据下载失败，请检查网络连接")
                sys.exit(1)
        
        # 初始化QLib
        qlib.init(provider_uri=str(PROJECT_ROOT / "data" / "qlib_data"))
        
        # 验证数据
        verify_data()
        
        # 获取数据信息
        get_data_info()
        
        logger.info("=" * 60)
        logger.info("QLib数据初始化完成!")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"初始化失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
