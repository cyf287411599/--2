#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LightGBM基础模型训练脚本
使用Alpha158因子库训练股票收益率预测模型

功能:
1. 加载Alpha158特征数据
2. 构建标签 (未来N日收益率)
3. 划分训练集、验证集、测试集
4. 训练LightGBM模型
5. 评估模型性能
6. 保存模型和训练日志

使用方法:
    python scripts/train_baseline.py
    python scripts/train_baseline.py --config configs/model_config.yaml
    python scripts/train_baseline.py --horizon 5 --n_estimators 1000
"""

import os
import sys
import argparse
import yaml
import json
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import warnings

warnings.filterwarnings('ignore')

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# 导入自定义模块
from models.lgb_model import LGBModel, LGBModelConfig, calculate_ic, evaluate_predictions
from features.alpha158 import Alpha158, Alpha158Config


def load_config(config_path: str) -> Dict:
    """
    加载配置文件
    
    Args:
        config_path: 配置文件路径
    
    Returns:
        配置字典
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def init_qlib():
    """初始化QLib"""
    try:
        import qlib
        from qlib.config import REG_CN
        
        qlib_config_path = os.path.join(project_root, "configs", "qlib_init.yaml")
        if os.path.exists(qlib_config_path):
            config = load_config(qlib_config_path)
            provider_uri = config.get("provider_uri", "e:/Project/量化2/data/qlib_data")
        else:
            provider_uri = "e:/Project/量化2/data/qlib_data"
        
        # 检查是否已初始化
        try:
            qlib.get_data_loader()
            print("QLib已初始化")
        except:
            qlib.init(provider_uri=provider_uri, region=REG_CN)
            print(f"QLib初始化完成: {provider_uri}")
            
        return True
    except ImportError:
        print("警告: QLib未安装，将使用模拟数据进行演示")
        return False
    except Exception as e:
        print(f"警告: QLib初始化失败: {e}")
        print("将使用模拟数据进行演示")
        return False


def load_data_using_qlib(config: Dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    使用QLib加载数据
    
    Args:
        config: 配置字典
    
    Returns:
        (特征DataFrame, 标签Series)
    """
    from qlib.data.dataset import DatasetH
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.contrib.data.handler import Alpha158 as QlibAlpha158
    
    dataset_config = {
        "class": "DatasetH",
        "module_path": "qlib.data.dataset",
        "kwargs": {
            "handler": {
                "class": "Alpha158",
                "module_path": "qlib.contrib.data.handler",
                "kwargs": {
                    "start_time": config['dataset']['train']['start_date'],
                    "end_time": config['dataset']['test']['end_date'],
                    "fit_start_time": config['dataset']['train']['start_date'],
                    "fit_end_time": config['dataset']['train']['end_date'],
                    "instruments": config['dataset']['instruments'],
                    "freq": config['dataset']['freq'],
                    "infer_processors": [
                        {"class": "ProcessInf", "kwargs": {}},
                        {"class": "ZScoreNorm", "kwargs": {}},
                        {"class": "Fillna", "kwargs": {}}
                    ],
                    "learn_processors": [
                        {"class": "DropnaLabel", "kwargs": {}},
                        {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}}
                    ],
                    "label": ["Ref($close, -{}) / $close - 1".format(config['label']['horizon'])]
                }
            },
            "segments": {
                "train": (config['dataset']['train']['start_date'], config['dataset']['train']['end_date']),
                "valid": (config['dataset']['valid']['start_date'], config['dataset']['valid']['end_date']),
                "test": (config['dataset']['test']['start_date'], config['dataset']['test']['end_date'])
            }
        }
    }
    
    print("正在加载数据集...")
    dataset = DatasetH(**dataset_config['kwargs'])
    
    # 获取训练数据
    train_data = dataset.prepare("train", col_set=["feature", "label"])
    valid_data = dataset.prepare("valid", col_set=["feature", "label"])
    test_data = dataset.prepare("test", col_set=["feature", "label"])
    
    print(f"训练集样本数: {len(train_data)}")
    print(f"验证集样本数: {len(valid_data)}")
    print(f"测试集样本数: {len(test_data)}")
    
    return train_data, valid_data, test_data


def generate_mock_data(config: Dict, n_stocks: int = 100, n_days: int = 2500) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    生成模拟数据用于测试
    
    Args:
        config: 配置字典
        n_stocks: 股票数量
        n_days: 天数
    
    Returns:
        (训练数据, 验证数据, 测试数据)
    """
    print("\n生成模拟数据用于演示...")
    
    np.random.seed(42)
    
    # 生成日期
    dates = pd.date_range(start='2010-01-01', periods=n_days, freq='B')
    
    # 生成股票代码
    stocks = [f"SH{600000+i:06d}" for i in range(n_stocks)]
    
    # 生成特征 (158个因子)
    n_features = 158
    feature_names = [f"factor_{i}" for i in range(n_features)]
    
    # 生成多索引 (日期, 股票)
    index = pd.MultiIndex.from_product([dates, stocks], names=['datetime', 'instrument'])
    
    # 生成特征数据
    n_samples = len(dates) * n_stocks
    features = np.random.randn(n_samples, n_features)
    
    # 添加一些缺失值和无穷值
    nan_mask = np.random.random(n_samples * n_features) < 0.01
    features.flat[nan_mask] = np.nan
    inf_mask = np.random.random(n_samples * n_features) < 0.001
    features.flat[inf_mask] = np.inf
    
    # 生成标签 (未来N日收益率)
    horizon = config['label']['horizon']
    labels = np.random.randn(n_samples) * 0.02  # 日收益率标准差约2%
    
    # 创建DataFrame
    feature_df = pd.DataFrame(features, index=index, columns=feature_names)
    label_df = pd.DataFrame(labels, index=index, columns=['label'])
    
    # 合并
    data = pd.concat([feature_df, label_df], axis=1)
    
    # 划分数据集
    train_end = int(n_days * 0.7)
    valid_end = int(n_days * 0.8)
    
    train_dates = dates[:train_end]
    valid_dates = dates[train_end:valid_end]
    test_dates = dates[valid_end:]
    
    train_data = data.loc[train_dates]
    valid_data = data.loc[valid_dates]
    test_data = data.loc[test_dates]
    
    print(f"训练集: {train_data.index.get_level_values(0).min().strftime('%Y-%m-%d')} ~ {train_data.index.get_level_values(0).max().strftime('%Y-%m-%d')}")
    print(f"验证集: {valid_data.index.get_level_values(0).min().strftime('%Y-%m-%d')} ~ {valid_data.index.get_level_values(0).max().strftime('%Y-%m-%d')}")
    print(f"测试集: {test_data.index.get_level_values(0).min().strftime('%Y-%m-%d')} ~ {test_data.index.get_level_values(0).max().strftime('%Y-%m-%d')}")
    
    return train_data, valid_data, test_data


def prepare_data_for_training(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    准备训练数据
    
    Args:
        data: 原始数据
    
    Returns:
        (特征DataFrame, 标签Series)
    """
    # 分离特征和标签
    if 'label' in data.columns:
        y = data['label'].copy()
        X = data.drop(columns=['label'])
    else:
        # 假设最后一列是标签
        y = data.iloc[:, -1].copy()
        X = data.iloc[:, :-1]
    
    # 处理无穷值
    X = X.replace([np.inf, -np.inf], np.nan)
    
    # 处理缺失值 - 使用中位数填充
    X = X.fillna(X.median())
    
    # 如果还有缺失值，用0填充
    X = X.fillna(0)
    
    return X, y


def train_model(config: Dict, train_data: pd.DataFrame, 
                valid_data: pd.DataFrame) -> LGBModel:
    """
    训练模型
    
    Args:
        config: 配置字典
        train_data: 训练数据
        valid_data: 验证数据
    
    Returns:
        训练好的模型
    """
    print("\n" + "=" * 60)
    print("准备训练数据")
    print("=" * 60)
    
    # 准备训练数据
    X_train, y_train = prepare_data_for_training(train_data)
    X_valid, y_valid = prepare_data_for_training(valid_data)
    
    print(f"\n训练集形状: {X_train.shape}")
    print(f"验证集形状: {X_valid.shape}")
    print(f"特征数量: {X_train.shape[1]}")
    
    # 创建模型配置
    model_config = LGBModelConfig(
        objective=config['model']['objective'],
        metric=config['model']['metric'],
        num_leaves=config['model']['num_leaves'],
        max_depth=config['model']['max_depth'],
        min_data_in_leaf=config['model']['min_data_in_leaf'],
        learning_rate=config['model']['learning_rate'],
        n_estimators=config['model']['n_estimators'],
        feature_fraction=config['model']['feature_fraction'],
        bagging_fraction=config['model']['bagging_fraction'],
        bagging_freq=config['model']['bagging_freq'],
        lambda_l1=config['model']['lambda_l1'],
        lambda_l2=config['model']['lambda_l2'],
        early_stopping_rounds=config['model']['early_stopping_rounds'],
        num_threads=config['model']['num_threads'],
        verbose=config['model']['verbose'],
        random_state=config['model']['random_state']
    )
    
    # 创建并训练模型
    model = LGBModel(model_config)
    model.fit(X_train, y_train, X_valid, y_valid)
    
    return model


def evaluate_model(model: LGBModel, test_data: pd.DataFrame) -> Dict:
    """
    评估模型
    
    Args:
        model: 训练好的模型
        test_data: 测试数据
    
    Returns:
        评估结果字典
    """
    print("\n" + "=" * 60)
    print("模型评估")
    print("=" * 60)
    
    # 准备测试数据
    X_test, y_test = prepare_data_for_training(test_data)
    
    # 预测
    predictions = model.predict(X_test)
    
    # 整体评估
    metrics = evaluate_predictions(predictions, y_test.values)
    
    print("\n整体评估指标:")
    print(f"  IC (Spearman): {metrics['ic']:.4f}")
    print(f"  IC (Pearson): {metrics['pearson_ic']:.4f}")
    print(f"  MSE: {metrics['mse']:.6f}")
    print(f"  RMSE: {metrics['rmse']:.6f}")
    print(f"  MAE: {metrics['mae']:.6f}")
    print(f"  样本数: {metrics['sample_count']}")
    
    # 按日期计算IC
    print("\n计算每日IC...")
    test_data_copy = test_data.copy()
    test_data_copy['prediction'] = predictions
    
    # 获取日期索引
    if isinstance(test_data_copy.index, pd.MultiIndex):
        dates = test_data_copy.index.get_level_values(0).unique()
        daily_ics = []
        
        for date in dates:
            daily_data = test_data_copy.loc[date]
            if len(daily_data) > 10:  # 至少10个样本
                ic = calculate_ic(
                    daily_data['prediction'].values,
                    daily_data['label'].values if 'label' in daily_data.columns else daily_data.iloc[:, -2].values
                )
                daily_ics.append(ic)
        
        if daily_ics:
            mean_ic = np.nanmean(daily_ics)
            icir = mean_ic / np.nanstd(daily_ics) if np.nanstd(daily_ics) > 0 else 0
            positive_ic_ratio = np.mean(np.array(daily_ics) > 0)
            
            print(f"\n每日IC统计:")
            print(f"  平均IC: {mean_ic:.4f}")
            print(f"  ICIR: {icir:.4f}")
            print(f"  正IC比例: {positive_ic_ratio:.2%}")
            print(f"  IC标准差: {np.nanstd(daily_ics):.4f}")
            
            metrics['daily_mean_ic'] = mean_ic
            metrics['icir'] = icir
            metrics['positive_ic_ratio'] = positive_ic_ratio
            metrics['daily_ic_std'] = np.nanstd(daily_ics)
    
    return metrics


def save_results(model: LGBModel, metrics: Dict, config: Dict) -> str:
    """
    保存训练结果
    
    Args:
        model: 训练好的模型
        metrics: 评估指标
        config: 配置字典
    
    Returns:
        模型保存路径
    """
    print("\n" + "=" * 60)
    print("保存训练结果")
    print("=" * 60)
    
    # 创建保存目录
    model_dir = config['output']['model_dir']
    os.makedirs(model_dir, exist_ok=True)
    
    # 生成模型文件名
    date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_filename = f"lgb_model_{date_str}.pkl"
    model_path = os.path.join(model_dir, model_filename)
    
    # 保存模型
    model.save(model_path)
    
    # 保存特征重要性
    if config['output']['save_feature_importance']:
        importance_df = model.get_feature_importance(top_n=50)
        importance_path = os.path.join(model_dir, f"feature_importance_{date_str}.csv")
        importance_df.to_csv(importance_path, encoding='utf-8')
        print(f"特征重要性已保存至: {importance_path}")
    
    # 保存训练日志
    log_path = os.path.join(model_dir, f"training_log_{date_str}.json")
    log_data = {
        "training_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": config,
        "model_info": model.get_model_info(),
        "metrics": {k: float(v) if isinstance(v, (np.floating, float)) else v 
                   for k, v in metrics.items()}
    }
    
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False)
    
    print(f"训练日志已保存至: {log_path}")
    
    return model_path


def print_feature_importance(model: LGBModel, top_n: int = 20):
    """
    打印特征重要性
    
    Args:
        model: 训练好的模型
        top_n: 显示前N个特征
    """
    print("\n" + "=" * 60)
    print(f"特征重要性 Top {top_n}")
    print("=" * 60)
    
    importance_df = model.get_feature_importance(top_n=top_n)
    print(importance_df.to_string())


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='训练LightGBM基础模型')
    parser.add_argument('--config', type=str, default='configs/model_config.yaml',
                       help='配置文件路径')
    parser.add_argument('--horizon', type=int, default=None,
                       help='预测期数 (覆盖配置文件)')
    parser.add_argument('--n_estimators', type=int, default=None,
                       help='迭代次数 (覆盖配置文件)')
    parser.add_argument('--learning_rate', type=float, default=None,
                       help='学习率 (覆盖配置文件)')
    args = parser.parse_args()
    
    print("=" * 60)
    print("LightGBM基础模型训练")
    print("=" * 60)
    print(f"配置文件: {args.config}")
    print(f"训练时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 加载配置
    config_path = os.path.join(project_root, args.config)
    if os.path.exists(config_path):
        config = load_config(config_path)
    else:
        print(f"警告: 配置文件 {config_path} 不存在，使用默认配置")
        config = {
            'label': {'horizon': 5, 'type': 'future_return'},
            'dataset': {
                'train': {'start_date': '2010-01-01', 'end_date': '2017-12-31'},
                'valid': {'start_date': '2018-01-01', 'end_date': '2018-12-31'},
                'test': {'start_date': '2019-01-01', 'end_date': '2020-09-25'},
                'instruments': 'csi300',
                'freq': 'day'
            },
            'model': {
                'objective': 'regression',
                'metric': 'mse',
                'num_leaves': 31,
                'max_depth': 6,
                'min_data_in_leaf': 50,
                'learning_rate': 0.05,
                'n_estimators': 1000,
                'feature_fraction': 0.8,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'lambda_l1': 0.0,
                'lambda_l2': 0.0,
                'early_stopping_rounds': 50,
                'num_threads': 4,
                'verbose': -1,
                'random_state': 42
            },
            'output': {
                'model_dir': 'e:/Project/量化2/models/saved',
                'save_feature_importance': True
            }
        }
    
    # 覆盖命令行参数
    if args.horizon is not None:
        config['label']['horizon'] = args.horizon
    if args.n_estimators is not None:
        config['model']['n_estimators'] = args.n_estimators
    if args.learning_rate is not None:
        config['model']['learning_rate'] = args.learning_rate
    
    print(f"\n标签类型: {config['label']['type']}")
    print(f"预测期数: {config['label']['horizon']}日")
    print(f"迭代次数: {config['model']['n_estimators']}")
    print(f"学习率: {config['model']['learning_rate']}")
    
    # 初始化QLib
    qlib_available = init_qlib()
    
    # 加载数据
    if qlib_available:
        try:
            train_data, valid_data, test_data = load_data_using_qlib(config)
        except Exception as e:
            print(f"QLib数据加载失败: {e}")
            print("使用模拟数据进行演示...")
            train_data, valid_data, test_data = generate_mock_data(config)
    else:
        train_data, valid_data, test_data = generate_mock_data(config)
    
    # 训练模型
    model = train_model(config, train_data, valid_data)
    
    # 打印特征重要性
    print_feature_importance(model, top_n=20)
    
    # 评估模型
    metrics = evaluate_model(model, test_data)
    
    # 保存结果
    model_path = save_results(model, metrics, config)
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    print(f"模型保存路径: {model_path}")
    print(f"验证集IC: {metrics.get('ic', 'N/A'):.4f}")
    if 'daily_mean_ic' in metrics:
        print(f"测试集平均IC: {metrics['daily_mean_ic']:.4f}")
        print(f"ICIR: {metrics['icir']:.4f}")
    
    return model, metrics


if __name__ == "__main__":
    model, metrics = main()
