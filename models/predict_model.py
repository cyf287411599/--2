#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LightGBM模型预测脚本

功能:
1. 加载训练好的LightGBM模型
2. 加载测试集数据
3. 进行预测
4. 评估预测结果
5. 保存预测结果和评估指标
"""

import os
import sys
import yaml
import numpy as np
import pandas as pd
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath('e:\\Project\\量化2'))

from models.lgb_model import LGBModel, evaluate_predictions
import qlib
from qlib.utils import init_instance_by_config


class ModelPredictor:
    """模型预测器类"""
    
    def __init__(self, config_path: str, model_path: str):
        """
        初始化预测器
        
        Args:
            config_path: 配置文件路径
            model_path: 模型文件路径
        """
        self.config_path = config_path
        self.model_path = model_path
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
        # 创建预测结果目录
        self.prediction_dir = self.config['output']['prediction_dir']
        os.makedirs(self.prediction_dir, exist_ok=True)
        
        # 创建日志目录
        self.log_dir = self.config['training']['log_dir']
        os.makedirs(self.log_dir, exist_ok=True)
    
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
                    }
                },
                "segments": {
                    "test": [start_date, end_date],
                }
            }
        }
        
        # 初始化数据集
        dataset = init_instance_by_config(dataset_config)
        
        # 获取特征和标签
        X, y = dataset.prepare(segments=['test'], col_set=['feature', 'label'])
        
        # 处理数据格式
        X = X.reset_index(level=1, drop=True)
        y = y.reset_index(level=1, drop=True)
        
        feature_names = X.columns.tolist()
        
        print(f"特征数量: {len(feature_names)}")
        print(f"样本数量: {len(X)}")
        
        return X, y, feature_names
    
    def predict(self):
        """
        执行预测
        """
        print("=" * 80)
        print("开始模型预测")
        print("=" * 80)
        
        # 加载模型
        print(f"\n加载模型: {self.model_path}")
        model = LGBModel.load(self.model_path)
        
        # 加载测试数据
        test_start = self.config['dataset']['test']['start_date']
        test_end = self.config['dataset']['test']['end_date']
        X_test, y_test, feature_names = self._load_dataset(test_start, test_end)
        
        # 预测
        print("\n进行预测...")
        predictions = model.predict(X_test)
        
        print(f"预测结果形状: {predictions.shape}")
        
        # 评估预测结果
        print("\n" + "=" * 80)
        print("评估预测性能")
        print("=" * 80)
        
        test_metrics = evaluate_predictions(predictions, y_test.values.ravel())
        
        print("测试集性能:")
        for key, value in test_metrics.items():
            print(f"  {key}: {value:.4f}")
        
        # 保存预测结果
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        pred_filename = f"test_predictions_{timestamp}.csv"
        pred_path = os.path.join(self.prediction_dir, pred_filename)
        
        # 创建结果DataFrame
        results_df = pd.DataFrame({
            'prediction': predictions,
            'label': y_test.values.ravel()
        }, index=y_test.index)
        
        results_df.to_csv(pred_path)
        print(f"\n预测结果已保存至: {pred_path}")
        
        # 保存评估日志
        self._save_prediction_log(model, test_metrics, timestamp)
        
        print("\n" + "=" * 80)
        print("预测完成!")
        print("=" * 80)
        
        return pred_path, test_metrics
    
    def _save_prediction_log(self, model: LGBModel, metrics: dict, timestamp: str):
        """
        保存预测日志
        """
        log_path = os.path.join(self.log_dir, f"prediction_log_{timestamp}.txt")
        
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"预测日志 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            
            # 模型信息
            f.write("模型信息:\n")
            f.write(f"  模型路径: {self.model_path}\n")
            f.write(f"  最佳迭代次数: {model.best_iteration}\n")
            f.write(f"  特征数量: {len(model.feature_names)}\n")
            f.write("\n")
            
            # 测试集信息
            f.write("测试集信息:\n")
            f.write(f"  测试时间范围: {self.config['dataset']['test']['start_date']} 至 {self.config['dataset']['test']['end_date']}\n")
            f.write("\n")
            
            # 性能指标
            f.write("测试集性能指标:\n")
            for key, value in metrics.items():
                f.write(f"  {key}: {value:.4f}\n")
            f.write("\n")
            
            # 特征重要性前10
            f.write("特征重要性 Top 10:\n")
            importance_df = model.get_feature_importance(top_n=10)
            for idx, row in importance_df.iterrows():
                f.write(f"  {idx}. {row['feature']}: {row['importance']:.4f}\n")
            f.write("\n")
        
        print(f"预测日志已保存至: {log_path}")


def main():
    """
    主函数
    """
    print("=" * 80)
    print("LightGBM模型预测脚本")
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
    
    # 模型文件路径（需要用户指定）
    import argparse
    
    parser = argparse.ArgumentParser(description='LightGBM模型预测脚本')
    parser.add_argument('--model_path', type=str, required=True, 
                      help='训练好的模型文件路径')
    
    args = parser.parse_args()
    
    model_path = args.model_path
    
    if not os.path.exists(model_path):
        print(f"模型文件不存在: {model_path}")
        return
    
    # 创建预测器并执行预测
    predictor = ModelPredictor(config_path, model_path)
    pred_path, metrics = predictor.predict()
    
    print(f"\n预测结果路径: {pred_path}")
    print("\n性能指标:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
