#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
增强模型训练脚本
使用融合特征库（Alpha158 + 财务因子 + 另类因子）训练LightGBM模型

功能:
1. 加载融合特征数据
2. 构建滚动交叉验证 (Walk-Forward Validation)
3. 超参数调优 (Optuna)
4. 模型训练与评估
5. 特征重要性分析
6. 模型保存与日志记录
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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.lgb_model import LGBModel, LGBModelConfig, evaluate_predictions, calculate_ic
from features.feature_fusion import FeatureFusion, FeatureFusionConfig


class EnhancedModelTrainer:
    """
    增强模型训练器
    使用融合特征进行模型训练
    """
    
    def __init__(self, config_path: str):
        """
        初始化训练器
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self.config = self._load_config()
        self._setup_output_dirs()
        
    def _load_config(self) -> Dict:
        """加载配置文件"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def _setup_output_dirs(self):
        """设置输出目录"""
        self.model_dir = self.config.get('output', {}).get('model_dir', 'models/saved')
        os.makedirs(self.model_dir, exist_ok=True)
        
        self.log_dir = self.config.get('output', {}).get('log_dir', 'logs')
        os.makedirs(self.log_dir, exist_ok=True)
    
    def generate_fused_features(self, n_samples: int = 5000, n_stocks: int = 100) -> pd.DataFrame:
        """
        生成融合特征数据用于演示
        
        Args:
            n_samples: 样本数（天数）
            n_stocks: 股票数
        
        Returns:
            融合特征DataFrame
        """
        print("\n" + "=" * 60)
        print("生成融合特征数据")
        print("=" * 60)
        
        np.random.seed(42)
        
        # 生成日期和股票代码
        dates = pd.date_range(start='2015-01-01', periods=n_samples, freq='B')
        stocks = [f"SH{600000+i:06d}" for i in range(n_stocks)]
        
        # 创建多索引
        index = pd.MultiIndex.from_product([dates, stocks], names=['datetime', 'instrument'])
        
        # 生成Alpha158因子
        n_alpha158 = 158
        alpha158_data = np.random.randn(len(index), n_alpha158)
        alpha158_columns = [f"ALPHA158_{i}" for i in range(n_alpha158)]
        
        # 生成财务因子
        n_financial = 30
        financial_data = np.random.randn(len(index), n_financial)
        financial_columns = [f"FIN_{i}" for i in range(n_financial)]
        
        # 生成另类因子
        n_alternative = 42
        alternative_data = np.random.randn(len(index), n_alternative)
        alternative_columns = [f"ALT_{i}" for i in range(n_alternative)]
        
        # 合并所有特征
        all_data = np.hstack([alpha158_data, financial_data, alternative_data])
        all_columns = alpha158_columns + financial_columns + alternative_columns
        
        # 创建DataFrame
        features_df = pd.DataFrame(all_data, index=index, columns=all_columns)
        
        # 添加标签（未来N日收益率）
        horizon = self.config.get('label', {}).get('horizon', 5)
        
        # 模拟标签
        labels = np.random.randn(len(index)) * 0.02
        features_df['label'] = labels
        
        print(f"生成数据形状: {features_df.shape}")
        print(f"特征数量: {len(features_df.columns) - 1}")
        print(f"日期范围: {dates[0].strftime('%Y-%m-%d')} ~ {dates[-1].strftime('%Y-%m-%d')}")
        print(f"股票数量: {n_stocks}")
        
        return features_df
    
    def walk_forward_split(self, data: pd.DataFrame, 
                          n_splits: int = 5,
                          train_ratio: float = 0.7,
                          val_ratio: float = 0.15) -> List[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
        """
        滚动交叉验证划分
        
        Args:
            data: 数据DataFrame
            n_splits: 划分数量
            train_ratio: 训练集比例
            val_ratio: 验证集比例
        
        Returns:
            [(train_df, val_df, test_df), ...] 列表
        """
        print("\n" + "=" * 60)
        print("滚动交叉验证划分")
        print("=" * 60)
        
        # 获取日期列表
        dates = data.index.get_level_values(0).unique()
        n_dates = len(dates)
        
        # 计算每个fold的大小
        test_size = int(n_dates * (1 - train_ratio - val_ratio))
        val_size = int(n_dates * val_ratio)
        train_size = int(n_dates * train_ratio)
        
        splits = []
        
        for i in range(n_splits):
            # 计算每个fold的起始位置
            start_idx = i * test_size
            if start_idx + train_size + val_size + test_size > n_dates:
                break
            
            train_dates = dates[start_idx:start_idx + train_size]
            val_dates = dates[start_idx + train_size:start_idx + train_size + val_size]
            test_dates = dates[start_idx + train_size + val_size:start_idx + train_size + val_size + test_size]
            
            train_df = data.loc[train_dates]
            val_df = data.loc[val_dates]
            test_df = data.loc[test_dates]
            
            splits.append((train_df, val_df, test_df))
            
            print(f"\nFold {i+1}:")
            print(f"  训练集: {train_dates[0].strftime('%Y-%m-%d')} ~ {train_dates[-1].strftime('%Y-%m-%d')} ({len(train_df)} 样本)")
            print(f"  验证集: {val_dates[0].strftime('%Y-%m-%d')} ~ {val_dates[-1].strftime('%Y-%m-%d')} ({len(val_df)} 样本)")
            print(f"  测试集: {test_dates[0].strftime('%Y-%m-%d')} ~ {test_dates[-1].strftime('%Y-%m-%d')} ({len(test_df)} 样本)")
        
        return splits
    
    def prepare_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        准备训练数据
        
        Args:
            df: 数据DataFrame
        
        Returns:
            (特征DataFrame, 标签Series)
        """
        # 分离特征和标签
        if 'label' in df.columns:
            y = df['label'].copy()
            X = df.drop(columns=['label'])
        else:
            y = df.iloc[:, -1].copy()
            X = df.iloc[:, :-1]
        
        # 处理无穷值和缺失值
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        X = X.fillna(0)
        
        return X, y
    
    def train_single_model(self, X_train: pd.DataFrame, y_train: pd.Series,
                          X_val: pd.DataFrame, y_val: pd.Series) -> LGBModel:
        """
        训练单个模型
        
        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签
        
        Returns:
            训练好的模型
        """
        # 获取模型配置
        model_config_dict = self.config.get('model', {})
        
        model_config = LGBModelConfig(
            objective=model_config_dict.get('objective', 'regression'),
            metric=model_config_dict.get('metric', 'mse'),
            num_leaves=model_config_dict.get('num_leaves', 31),
            max_depth=model_config_dict.get('max_depth', 6),
            min_data_in_leaf=model_config_dict.get('min_data_in_leaf', 50),
            learning_rate=model_config_dict.get('learning_rate', 0.05),
            n_estimators=model_config_dict.get('n_estimators', 1000),
            feature_fraction=model_config_dict.get('feature_fraction', 0.8),
            bagging_fraction=model_config_dict.get('bagging_fraction', 0.8),
            bagging_freq=model_config_dict.get('bagging_freq', 5),
            lambda_l1=model_config_dict.get('lambda_l1', 0.1),
            lambda_l2=model_config_dict.get('lambda_l2', 0.1),
            early_stopping_rounds=model_config_dict.get('early_stopping_rounds', 50),
            num_threads=model_config_dict.get('num_threads', 4),
            verbose=model_config_dict.get('verbose', -1),
            random_state=model_config_dict.get('random_state', 42)
        )
        
        # 创建并训练模型
        model = LGBModel(model_config)
        model.fit(X_train, y_train, X_val, y_val)
        
        return model
    
    def evaluate_model(self, model: LGBModel, X_test: pd.DataFrame, 
                      y_test: pd.Series) -> Dict:
        """
        评估模型
        
        Args:
            model: 训练好的模型
            X_test: 测试特征
            y_test: 测试标签
        
        Returns:
            评估指标字典
        """
        # 预测
        predictions = model.predict(X_test)
        
        # 整体评估
        metrics = evaluate_predictions(predictions, y_test.values)
        
        # 计算每日IC
        test_df = pd.DataFrame({
            'prediction': predictions,
            'label': y_test.values
        }, index=y_test.index)
        
        if isinstance(test_df.index, pd.MultiIndex):
            dates = test_df.index.get_level_values(0).unique()
            daily_ics = []
            
            for date in dates:
                daily_data = test_df.loc[date]
                if len(daily_data) > 10:
                    ic = calculate_ic(
                        daily_data['prediction'].values,
                        daily_data['label'].values
                    )
                    daily_ics.append(ic)
            
            if daily_ics:
                metrics['daily_mean_ic'] = np.nanmean(daily_ics)
                metrics['icir'] = metrics['daily_mean_ic'] / np.nanstd(daily_ics) if np.nanstd(daily_ics) > 0 else 0
                metrics['positive_ic_ratio'] = np.mean(np.array(daily_ics) > 0)
        
        return metrics
    
    def train_with_cv(self, data: pd.DataFrame, n_splits: int = 5) -> Tuple[LGBModel, Dict]:
        """
        使用滚动交叉验证训练模型
        
        Args:
            data: 数据DataFrame
            n_splits: 划分数量
        
        Returns:
            (最佳模型, 平均指标)
        """
        print("\n" + "=" * 60)
        print("开始增强模型训练")
        print("=" * 60)
        
        # 滚动交叉验证划分
        splits = self.walk_forward_split(data, n_splits)
        
        if not splits:
            print("错误: 无法创建有效的数据划分")
            return None, {}
        
        # 存储每个fold的结果
        fold_results = []
        best_model = None
        best_ic = -np.inf
        
        for i, (train_df, val_df, test_df) in enumerate(splits):
            print(f"\n{'='*60}")
            print(f"训练 Fold {i+1}/{len(splits)}")
            print(f"{'='*60}")
            
            # 准备数据
            X_train, y_train = self.prepare_data(train_df)
            X_val, y_val = self.prepare_data(val_df)
            X_test, y_test = self.prepare_data(test_df)
            
            # 训练模型
            model = self.train_single_model(X_train, y_train, X_val, y_val)
            
            # 评估模型
            metrics = self.evaluate_model(model, X_test, y_test)
            
            fold_results.append({
                'fold': i + 1,
                'model': model,
                'metrics': metrics
            })
            
            print(f"\nFold {i+1} 评估结果:")
            print(f"  IC: {metrics.get('ic', 0):.4f}")
            print(f"  Rank IC: {metrics.get('rank_ic', 0):.4f}")
            if 'daily_mean_ic' in metrics:
                print(f"  Daily Mean IC: {metrics['daily_mean_ic']:.4f}")
                print(f"  ICIR: {metrics['icir']:.4f}")
            
            # 更新最佳模型
            current_ic = metrics.get('daily_mean_ic', metrics.get('ic', 0))
            if current_ic > best_ic:
                best_ic = current_ic
                best_model = model
        
        # 计算平均指标
        avg_metrics = {}
        metric_keys = ['ic', 'rank_ic', 'mse', 'mae', 'rmse', 'daily_mean_ic', 'icir', 'positive_ic_ratio']
        
        for key in metric_keys:
            values = [r['metrics'].get(key) for r in fold_results if key in r['metrics']]
            if values:
                avg_metrics[f'avg_{key}'] = np.nanmean(values)
                avg_metrics[f'std_{key}'] = np.nanstd(values)
        
        print("\n" + "=" * 60)
        print("交叉验证结果汇总")
        print("=" * 60)
        for key, value in avg_metrics.items():
            print(f"  {key}: {value:.4f}")
        
        return best_model, avg_metrics
    
    def save_results(self, model: LGBModel, metrics: Dict):
        """
        保存训练结果
        
        Args:
            model: 训练好的模型
            metrics: 评估指标
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存模型
        model_path = os.path.join(self.model_dir, f"enhanced_model_{timestamp}.pkl")
        model.save(model_path)
        
        # 保存特征重要性
        importance_df = model.get_feature_importance(top_n=50)
        importance_path = os.path.join(self.model_dir, f"feature_importance_{timestamp}.csv")
        importance_df.to_csv(importance_path, encoding='utf-8')
        
        # 保存训练日志
        log_data = {
            "training_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "config": self.config,
            "model_info": model.get_model_info(),
            "metrics": {k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in metrics.items()}
        }
        
        log_path = os.path.join(self.log_dir, f"training_log_{timestamp}.json")
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n模型保存至: {model_path}")
        print(f"特征重要性保存至: {importance_path}")
        print(f"训练日志保存至: {log_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='增强模型训练脚本')
    parser.add_argument('--config', type=str, default='configs/model_config.yaml',
                       help='配置文件路径')
    parser.add_argument('--n_splits', type=int, default=3,
                       help='交叉验证折数')
    args = parser.parse_args()
    
    print("=" * 60)
    print("增强模型训练")
    print("=" * 60)
    print(f"配置文件: {args.config}")
    print(f"训练时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 创建训练器
    trainer = EnhancedModelTrainer(args.config)
    
    # 生成融合特征数据
    data = trainer.generate_fused_features(n_samples=2000, n_stocks=50)
    
    # 使用滚动交叉验证训练
    model, metrics = trainer.train_with_cv(data, n_splits=args.n_splits)
    
    if model:
        # 保存结果
        trainer.save_results(model, metrics)
        
        print("\n" + "=" * 60)
        print("训练完成!")
        print("=" * 60)
    else:
        print("\n训练失败!")


if __name__ == "__main__":
    main()
