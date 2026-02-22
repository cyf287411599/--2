#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LightGBM模型封装模块
提供完整的模型训练、预测、保存和特征重要性分析功能

功能特性:
1. 支持回归和排序任务
2. 早停机制防止过拟合
3. 特征重要性分析和可视化
4. 模型保存和加载
5. 训练过程日志记录
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass, field
import pickle
import json
import os
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')


@dataclass
class LGBModelConfig:
    """LightGBM模型配置类"""
    
    # 模型类型
    objective: str = "regression"  # regression, rank_xendcg, binary
    metric: str = "mse"  # mse, mae, rmse, ndcg
    
    # 树结构参数
    num_leaves: int = 31
    max_depth: int = 6
    min_data_in_leaf: int = 50
    
    # 学习参数
    learning_rate: float = 0.05
    n_estimators: int = 1000
    
    # 特征采样
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    bagging_freq: int = 5
    
    # 正则化参数
    lambda_l1: float = 0.0
    lambda_l2: float = 0.0
    min_gain_to_split: float = 0.0
    
    # 早停参数
    early_stopping_rounds: int = 50
    
    # 并行参数
    num_threads: int = 4
    
    # 日志参数
    verbose: int = -1
    
    # 随机种子
    random_state: int = 42
    
    def to_dict(self) -> Dict:
        """转换为字典格式"""
        return {
            "objective": self.objective,
            "metric": self.metric,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_data_in_leaf": self.min_data_in_leaf,
            "learning_rate": self.learning_rate,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": self.bagging_freq,
            "lambda_l1": self.lambda_l1,
            "lambda_l2": self.lambda_l2,
            "min_gain_to_split": self.min_gain_to_split,
            "num_threads": self.num_threads,
            "verbose": self.verbose,
            "seed": self.random_state,
        }


class LGBModel:
    """
    LightGBM模型封装类
    
    提供完整的模型训练、预测、保存和特征重要性分析功能
    """
    
    def __init__(self, config: Optional[LGBModelConfig] = None):
        """
        初始化LightGBM模型
        
        Args:
            config: 模型配置对象
        """
        self.config = config or LGBModelConfig()
        self.model: Optional[lgb.Booster] = None
        self.feature_names: List[str] = []
        self.best_iteration: int = 0
        self.best_score: float = 0.0
        self.training_history: Dict = {}
        self.feature_importance: Dict[str, float] = {}
        
    def _prepare_data(self, X: Union[np.ndarray, pd.DataFrame], 
                      y: Optional[Union[np.ndarray, pd.Series]] = None,
                      group: Optional[np.ndarray] = None) -> lgb.Dataset:
        """
        准备LightGBM数据集
        
        Args:
            X: 特征数据
            y: 标签数据
            group: 分组信息 (用于排序任务)
        
        Returns:
            LightGBM数据集对象
        """
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X = X.values
        elif len(self.feature_names) == 0:
            self.feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        
        if y is not None:
            if isinstance(y, pd.Series):
                y = y.values
            
            # 处理无穷值和缺失值
            X = np.where(np.isinf(X), np.nan, X)
            y = np.where(np.isinf(y), np.nan, y)
            
            # 创建数据集
            if group is not None:
                dataset = lgb.Dataset(
                    data=X, 
                    label=y, 
                    feature_name=self.feature_names,
                    group=group
                )
            else:
                dataset = lgb.Dataset(
                    data=X, 
                    label=y, 
                    feature_name=self.feature_names
                )
            return dataset
        else:
            X = np.where(np.isinf(X), np.nan, X)
            return lgb.Dataset(
                data=X, 
                feature_name=self.feature_names,
                free_raw_data=False
            )
    
    def fit(self, X_train: Union[np.ndarray, pd.DataFrame],
            y_train: Union[np.ndarray, pd.Series],
            X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
            y_val: Optional[Union[np.ndarray, pd.Series]] = None,
            group_train: Optional[np.ndarray] = None,
            group_val: Optional[np.ndarray] = None,
            eval_names: List[str] = ["train", "valid"],
            callbacks: Optional[List] = None) -> "LGBModel":
        """
        训练模型
        
        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签
            group_train: 训练集分组 (排序任务)
            group_val: 验证集分组 (排序任务)
            eval_names: 评估集名称
            callbacks: 回调函数列表
        
        Returns:
            训练后的模型对象
        """
        print("=" * 60)
        print("开始训练LightGBM模型")
        print("=" * 60)
        
        # 准备训练数据
        print("\n准备训练数据...")
        train_data = self._prepare_data(X_train, y_train, group_train)
        
        # 准备验证数据
        valid_sets = [train_data]
        valid_names = [eval_names[0]]
        
        if X_val is not None and y_val is not None:
            print("准备验证数据...")
            val_data = self._prepare_data(X_val, y_val, group_val)
            valid_sets.append(val_data)
            valid_names.append(eval_names[1])
        
        # 获取模型参数
        params = self.config.to_dict()
        
        # 打印训练参数
        print("\n模型参数:")
        for key, value in params.items():
            print(f"  {key}: {value}")
        
        print(f"\n训练集样本数: {len(y_train)}")
        if X_val is not None:
            print(f"验证集样本数: {len(y_val)}")
        print(f"特征数量: {len(self.feature_names)}")
        print(f"早停轮数: {self.config.early_stopping_rounds}")
        
        # 训练模型
        print("\n开始训练...")
        start_time = datetime.now()
        
        self.model = lgb.train(
            params=params,
            train_set=train_data,
            num_boost_round=self.config.n_estimators,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks if callbacks else [
                lgb.log_evaluation(period=100),
                lgb.early_stopping(stopping_rounds=self.config.early_stopping_rounds, 
                                   first_metric_only=True)
            ]
        )
        
        end_time = datetime.now()
        training_time = (end_time - start_time).total_seconds()
        
        # 记录训练结果
        self.best_iteration = self.model.best_iteration
        self.best_score = self.model.best_score
        
        # 计算特征重要性
        self._calculate_feature_importance()
        
        # 打印训练结果
        print("\n" + "=" * 60)
        print("训练完成!")
        print("=" * 60)
        print(f"训练时间: {training_time:.2f} 秒")
        print(f"最佳迭代次数: {self.best_iteration}")
        print(f"最佳分数: {self.best_score}")
        
        return self
    
    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        模型预测
        
        Args:
            X: 特征数据
        
        Returns:
            预测结果
        """
        if self.model is None:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        # 处理无穷值
        X = np.where(np.isinf(X), np.nan, X)
        
        predictions = self.model.predict(X, num_iteration=self.best_iteration)
        return predictions
    
    def _calculate_feature_importance(self, importance_type: str = "gain") -> None:
        """
        计算特征重要性
        
        Args:
            importance_type: 重要性类型 (gain, split)
        """
        if self.model is None:
            return
        
        importance = self.model.feature_importance(importance_type=importance_type)
        self.feature_importance = dict(zip(self.feature_names, importance))
        
        # 按重要性排序
        self.feature_importance = dict(
            sorted(self.feature_importance.items(), key=lambda x: x[1], reverse=True)
        )
    
    def get_feature_importance(self, top_n: int = 20, 
                               importance_type: str = "gain") -> pd.DataFrame:
        """
        获取特征重要性DataFrame
        
        Args:
            top_n: 返回前N个重要特征
            importance_type: 重要性类型
        
        Returns:
            特征重要性DataFrame
        """
        if not self.feature_importance:
            self._calculate_feature_importance(importance_type)
        
        df = pd.DataFrame({
            "feature": list(self.feature_importance.keys()),
            "importance": list(self.feature_importance.values())
        })
        
        df = df.sort_values("importance", ascending=False).head(top_n)
        df = df.reset_index(drop=True)
        df.index = df.index + 1  # 从1开始编号
        
        return df
    
    def plot_feature_importance(self, top_n: int = 20, 
                                figsize: Tuple[int, int] = (10, 8),
                                save_path: Optional[str] = None) -> None:
        """
        绘制特征重要性条形图
        
        Args:
            top_n: 显示前N个重要特征
            figsize: 图形大小
            save_path: 保存路径
        """
        import matplotlib.pyplot as plt
        
        importance_df = self.get_feature_importance(top_n)
        
        plt.figure(figsize=figsize)
        plt.barh(range(len(importance_df)), importance_df["importance"].values[::-1])
        plt.yticks(range(len(importance_df)), importance_df["feature"].values[::-1])
        plt.xlabel("Feature Importance (Gain)")
        plt.ylabel("Feature Name")
        plt.title(f"Top {top_n} Feature Importance")
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"特征重要性图已保存至: {save_path}")
        
        plt.show()
    
    def save(self, filepath: str, save_config: bool = True) -> None:
        """
        保存模型
        
        Args:
            filepath: 保存路径
            save_config: 是否同时保存配置
        """
        if self.model is None:
            raise ValueError("模型尚未训练，无法保存")
        
        # 确保目录存在
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)
        
        # 保存模型
        model_data = {
            "model": self.model,
            "feature_names": self.feature_names,
            "best_iteration": self.best_iteration,
            "best_score": self.best_score,
            "feature_importance": self.feature_importance,
            "training_history": self.training_history,
        }
        
        with open(filepath, "wb") as f:
            pickle.dump(model_data, f)
        
        print(f"模型已保存至: {filepath}")
        
        # 保存配置
        if save_config:
            config_path = filepath.replace(".pkl", "_config.json")
            config_data = {
                "config": self.config.__dict__,
                "best_iteration": self.best_iteration,
                "best_score": self.best_score,
                "feature_count": len(self.feature_names),
                "save_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(config_data, f, indent=2, ensure_ascii=False)
            
            print(f"模型配置已保存至: {config_path}")
    
    @classmethod
    def load(cls, filepath: str) -> "LGBModel":
        """
        加载模型
        
        Args:
            filepath: 模型文件路径
        
        Returns:
            加载的模型对象
        """
        with open(filepath, "rb") as f:
            model_data = pickle.load(f)
        
        instance = cls()
        instance.model = model_data["model"]
        instance.feature_names = model_data["feature_names"]
        instance.best_iteration = model_data["best_iteration"]
        instance.best_score = model_data["best_score"]
        instance.feature_importance = model_data["feature_importance"]
        instance.training_history = model_data.get("training_history", {})
        
        print(f"模型已从 {filepath} 加载")
        print(f"最佳迭代次数: {instance.best_iteration}")
        print(f"特征数量: {len(instance.feature_names)}")
        
        return instance
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        Returns:
            模型信息字典
        """
        return {
            "model_type": "LightGBM",
            "objective": self.config.objective,
            "metric": self.config.metric,
            "num_features": len(self.feature_names),
            "best_iteration": self.best_iteration,
            "best_score": self.best_score,
            "num_leaves": self.config.num_leaves,
            "max_depth": self.config.max_depth,
            "learning_rate": self.config.learning_rate,
            "feature_importance_top10": list(self.feature_importance.keys())[:10] if self.feature_importance else []
        }


def calculate_ic(predictions: np.ndarray, labels: np.ndarray, 
                  method: str = "spearman") -> float:
    """
    计算信息系数 (Information Coefficient)
    
    Args:
        predictions: 预测值
        labels: 真实标签
        method: 相关系数方法 (spearman, pearson)
    
    Returns:
        IC值
    """
    from scipy import stats
    
    # 移除NaN
    valid_mask = ~(np.isnan(predictions) | np.isnan(labels))
    predictions = predictions[valid_mask]
    labels = labels[valid_mask]
    
    if len(predictions) < 2:
        return np.nan
    
    if method == "spearman":
        ic, _ = stats.spearmanr(predictions, labels)
    else:
        ic, _ = stats.pearsonr(predictions, labels)
    
    return ic


def calculate_rank_ic(predictions: np.ndarray, labels: np.ndarray) -> float:
    """
    计算Rank IC (排名相关系数)
    
    Args:
        predictions: 预测值
        labels: 真实标签
    
    Returns:
        Rank IC值
    """
    return calculate_ic(predictions, labels, method="spearman")


def evaluate_predictions(predictions: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """
    评估预测结果
    
    Args:
        predictions: 预测值
        labels: 真实标签
    
    Returns:
        评估指标字典
    """
    from scipy import stats
    
    # 移除NaN
    valid_mask = ~(np.isnan(predictions) | np.isnan(labels))
    predictions = predictions[valid_mask]
    labels = labels[valid_mask]
    
    if len(predictions) < 2:
        return {
            "ic": np.nan,
            "rank_ic": np.nan,
            "mse": np.nan,
            "mae": np.nan,
            "rmse": np.nan,
            "sample_count": 0
        }
    
    # 计算各项指标
    ic, _ = stats.spearmanr(predictions, labels)
    pearson_ic, _ = stats.pearsonr(predictions, labels)
    mse = np.mean((predictions - labels) ** 2)
    mae = np.mean(np.abs(predictions - labels))
    rmse = np.sqrt(mse)
    
    return {
        "ic": ic,
        "rank_ic": ic,
        "pearson_ic": pearson_ic,
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "sample_count": len(predictions)
    }


if __name__ == "__main__":
    # 测试代码
    print("=" * 60)
    print("LightGBM模型测试")
    print("=" * 60)
    
    # 创建测试数据
    np.random.seed(42)
    n_samples = 1000
    n_features = 20
    
    X_train = np.random.randn(n_samples, n_features)
    y_train = np.random.randn(n_samples)
    
    X_val = np.random.randn(200, n_features)
    y_val = np.random.randn(200)
    
    # 创建模型配置
    config = LGBModelConfig(
        n_estimators=100,
        early_stopping_rounds=10
    )
    
    # 创建并训练模型
    model = LGBModel(config)
    model.fit(X_train, y_train, X_val, y_val)
    
    # 预测
    predictions = model.predict(X_val)
    print(f"\n预测结果形状: {predictions.shape}")
    
    # 评估
    metrics = evaluate_predictions(predictions, y_val)
    print("\n评估指标:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # 特征重要性
    print("\n特征重要性 Top 10:")
    importance_df = model.get_feature_importance(top_n=10)
    print(importance_df)
    
    print("\n" + "=" * 60)
    print("测试完成!")
