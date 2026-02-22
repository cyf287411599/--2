#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LightGBM模型训练脚本

功能:
1. 加载QLib数据集和Alpha158特征
2. 训练LightGBM模型
3. 评估模型性能
4. 保存训练结果
"""

import os
import sys
import yaml
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath('e:\\Project\\量化2'))

from models.lgb_model import LGBModel, LGBModelConfig, evaluate_predictions
import qlib
from qlib.data import D
from qlib.data.dataset import DatasetH
from qlib.workflow import R
from qlib.workflow.record_temp import SignalRecord
from qlib.utils import init_instance_by_config


class ModelTrainer:
    """模型训练器类"""
    
    def __init__(self, config_path: str):
        """
        初始化训练器
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self.config = self._load_config()
        self._setup_output_dirs()
        
    def _load_config(self) -> dict:
        """
        加载配置文件
        """
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def _setup_output_dirs(self):
        """
        设置输出目录
        """
        # 创建模型保存目录
        self.model_dir = self.config['output']['model_dir']
        os.makedirs(self.model_dir, exist_ok=True)
        
        # 创建日志目录
        self.log_dir = self.config['training']['log_dir']
        os.makedirs(self.log_dir, exist_ok=True)
        
        # 创建预测结果目录
        self.prediction_dir = self.config['output']['prediction_dir']
        os.makedirs(self.prediction_dir, exist_ok=True)
    
    def _load_dataset(self, start_date: str, end_date: str) -> tuple:
        """
        加载QLib数据集
        
        Args:
            start_date: 开始日期
            end_date: 结束日期
        
        Returns:
            (X, y, feature_names): 特征、标签和特征名称
        """
        print(f"\n加载数据集 {start_date} 至 {end_date}")
        
        # 加载Alpha158特征配置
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
                        # 减少内存使用
                        "process_type": "serial",
                    }
                },
                "segments": {
                    "train": [start_date, end_date],
                }
            }
        }
        
        # 初始化数据集
        dataset = init_instance_by_config(dataset_config)
        
        # 获取特征和标签
        print("准备数据中...")
        X, y = dataset.prepare(segments=['train'], col_set=['feature', 'label'])
        
        # 处理数据格式
        X = X.reset_index(level=1, drop=True)
        y = y.reset_index(level=1, drop=True)
        
        feature_names = X.columns.tolist()
        
        print(f"特征数量: {len(feature_names)}")
        print(f"样本数量: {len(X)}")
        
        # 清理内存
        import gc
        gc.collect()
        
        return X, y, feature_names
    
    def train(self):
        """
        训练模型
        """
        print("=" * 80)
        print("开始训练LightGBM模型")
        print("=" * 80)
        
        # 加载训练数据
        train_start = self.config['dataset']['train']['start_date']
        train_end = self.config['dataset']['train']['end_date']
        X_train, y_train, feature_names = self._load_dataset(train_start, train_end)
        
        # 加载验证数据
        valid_start = self.config['dataset']['valid']['start_date']
        valid_end = self.config['dataset']['valid']['end_date']
        X_valid, y_valid, _ = self._load_dataset(valid_start, valid_end)
        
        # 创建模型配置
        model_config = LGBModelConfig(
            objective=self.config['model']['objective'],
            metric=self.config['model']['metric'],
            num_leaves=self.config['model']['num_leaves'],
            max_depth=self.config['model']['max_depth'],
            min_data_in_leaf=self.config['model']['min_data_in_leaf'],
            learning_rate=self.config['model']['learning_rate'],
            n_estimators=self.config['model']['n_estimators'],
            feature_fraction=self.config['model']['feature_fraction'],
            bagging_fraction=self.config['model']['bagging_fraction'],
            bagging_freq=self.config['model']['bagging_freq'],
            lambda_l1=self.config['model']['lambda_l1'],
            lambda_l2=self.config['model']['lambda_l2'],
            min_gain_to_split=self.config['model']['min_gain_to_split'],
            early_stopping_rounds=self.config['model']['early_stopping_rounds'],
            num_threads=2,  # 减少线程数，降低内存使用
            verbose=self.config['model']['verbose'],
            random_state=self.config['model']['random_state']
        )
        
        # 创建模型
        model = LGBModel(model_config)
        
        # 训练模型
        model.fit(X_train, y_train, X_valid, y_valid)
        
        # 评估模型
        print("\n" + "=" * 80)
        print("评估模型性能")
        print("=" * 80)
        
        # 在验证集上评估
        valid_preds = model.predict(X_valid)
        valid_metrics = evaluate_predictions(valid_preds, y_valid.values.ravel())
        
        print("验证集性能:")
        for key, value in valid_metrics.items():
            print(f"  {key}: {value:.4f}")
        
        # 保存模型
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_filename = self.config['output']['model_filename'].format(date=timestamp)
        model_path = os.path.join(self.model_dir, model_filename)
        
        model.save(model_path)
        
        # 保存特征重要性
        if self.config['output']['save_feature_importance']:
            importance_df = model.get_feature_importance(top_n=30)
            importance_path = os.path.join(self.model_dir, f"feature_importance_{timestamp}.csv")
            importance_df.to_csv(importance_path, index=False)
            print(f"\n特征重要性已保存至: {importance_path}")
        
        # 保存验证结果
        if self.config['output']['save_predictions']:
            valid_results = pd.DataFrame({
                'prediction': valid_preds,
                'label': y_valid.values.ravel()
            }, index=y_valid.index)
            pred_path = os.path.join(self.prediction_dir, f"valid_predictions_{timestamp}.csv")
            valid_results.to_csv(pred_path)
            print(f"验证集预测结果已保存至: {pred_path}")
        
        # 记录训练日志
        self._save_training_log(model, valid_metrics, timestamp)
        
        print("\n" + "=" * 80)
        print("训练完成!")
        print("=" * 80)
        
        return model_path
    
    def _save_training_log(self, model: LGBModel, metrics: dict, timestamp: str):
        """
        保存训练日志
        """
        log_path = os.path.join(self.log_dir, f"training_log_{timestamp}.txt")
        
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"训练日志 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            
            # 模型配置
            f.write("模型配置:\n")
            for key, value in model.config.__dict__.items():
                f.write(f"  {key}: {value}\n")
            f.write("\n")
            
            # 训练信息
            f.write("训练信息:\n")
            f.write(f"  最佳迭代次数: {model.best_iteration}\n")
            f.write(f"  最佳分数: {model.best_score}\n")
            f.write(f"  特征数量: {len(model.feature_names)}\n")
            f.write("\n")
            
            # 性能指标
            f.write("验证集性能指标:\n")
            for key, value in metrics.items():
                f.write(f"  {key}: {value:.4f}\n")
            f.write("\n")
            
            # 特征重要性前10
            f.write("特征重要性 Top 10:\n")
            importance_df = model.get_feature_importance(top_n=10)
            for idx, row in importance_df.iterrows():
                f.write(f"  {idx}. {row['feature']}: {row['importance']:.4f}\n")
            f.write("\n")
            
            # 数据集信息
            f.write("数据集信息:\n")
            f.write(f"  训练集: {self.config['dataset']['train']['start_date']} 至 {self.config['dataset']['train']['end_date']}\n")
            f.write(f"  验证集: {self.config['dataset']['valid']['start_date']} 至 {self.config['dataset']['valid']['end_date']}\n")
            f.write(f"  测试集: {self.config['dataset']['test']['start_date']} 至 {self.config['dataset']['test']['end_date']}\n")
            f.write("\n")
        
        print(f"训练日志已保存至: {log_path}")


def main():
    """
    主函数
    """
    print("=" * 80)
    print("LightGBM模型训练脚本")
    print("=" * 80)
    
    # 检查QLib环境
    try:
        # 直接指定数据路径初始化QLib
        provider_uri = "e:\\Project\\量化2\\data\\qlib_data"
        qlib.init(provider_uri=provider_uri)
        print(f"QLib环境初始化成功，数据路径: {provider_uri}")
    except Exception as e:
        print(f"QLib环境初始化失败: {e}")
        print("请先运行 Phase 1.1 初始化QLib环境")
        return
    
    # 加载配置文件
    config_path = "e:\\Project\\量化2\\configs\\model_config.yaml"
    
    if not os.path.exists(config_path):
        print(f"配置文件不存在: {config_path}")
        return
    
    # 创建训练器并开始训练
    trainer = ModelTrainer(config_path)
    model_path = trainer.train()
    
    print(f"\n模型保存路径: {model_path}")


if __name__ == "__main__":
    main()
