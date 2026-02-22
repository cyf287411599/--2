#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
特征融合与降维模块
将Alpha158 + 财务因子 + 另类因子构建为全局大特征矩阵
执行多重共线性处理，通过特征重要性、SHAP值或相关性矩阵剔除冗余因子

功能特性:
1. 多源特征融合
2. 特征相关性分析
3. 多重共线性处理 (VIF分析)
4. 特征重要性筛选
5. SHAP值分析
6. 降维处理 (PCA等)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings

warnings.filterwarnings('ignore')


@dataclass
class FeatureFusionConfig:
    """特征融合配置类"""
    
    # 相关性阈值
    correlation_threshold: float = 0.95  # 高相关性阈值
    
    # VIF阈值
    vif_threshold: float = 10.0  # 方差膨胀因子阈值
    
    # 特征重要性筛选
    importance_threshold: float = 0.001  # 重要性阈值
    top_k_features: int = 100  # 保留前K个重要特征
    
    # PCA降维配置
    use_pca: bool = False
    pca_variance_ratio: float = 0.95  # 保留的方差比例
    
    # 缺失值处理
    max_nan_ratio: float = 0.3  # 最大缺失值比例
    
    # 标准化配置
    standardize: bool = True


class FeatureFusion:
    """
    特征融合与降维类
    提供完整的特征融合、筛选和降维功能
    """
    
    def __init__(self, config: Optional[FeatureFusionConfig] = None):
        """
        初始化特征融合器
        
        Args:
            config: 特征融合配置
        """
        self.config = config or FeatureFusionConfig()
        self.feature_importance: Dict[str, float] = {}
        self.selected_features: List[str] = []
        self.removed_features: Dict[str, str] = {}  # 被移除的因子及原因
        self.scaler: Optional[StandardScaler] = None
        self.pca: Optional[PCA] = None
    
    def merge_features(self, alpha158_df: pd.DataFrame, 
                      financial_df: Optional[pd.DataFrame] = None,
                      alternative_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        融合多源特征
        
        Args:
            alpha158_df: Alpha158因子DataFrame
            financial_df: 财务因子DataFrame
            alternative_df: 另类因子DataFrame
        
        Returns:
            融合后的特征DataFrame
        """
        print("=" * 60)
        print("特征融合")
        print("=" * 60)
        
        # 从Alpha158开始
        merged_df = alpha158_df.copy()
        print(f"\nAlpha158因子: {len(alpha158_df.columns)} 个")
        
        # 合并财务因子
        if financial_df is not None and not financial_df.empty:
            # 对齐索引
            common_index = merged_df.index.intersection(financial_df.index)
            if len(common_index) > 0:
                merged_df = merged_df.loc[common_index]
                financial_df = financial_df.loc[common_index]
                merged_df = pd.concat([merged_df, financial_df], axis=1)
                print(f"财务因子: {len(financial_df.columns)} 个")
            else:
                print("警告: 财务因子与Alpha158因子索引不匹配，跳过合并")
        
        # 合并另类因子
        if alternative_df is not None and not alternative_df.empty:
            # 对齐索引
            common_index = merged_df.index.intersection(alternative_df.index)
            if len(common_index) > 0:
                merged_df = merged_df.loc[common_index]
                alternative_df = alternative_df.loc[common_index]
                merged_df = pd.concat([merged_df, alternative_df], axis=1)
                print(f"另类因子: {len(alternative_df.columns)} 个")
            else:
                print("警告: 另类因子与已有因子索引不匹配，跳过合并")
        
        print(f"\n融合后总因子数: {len(merged_df.columns)} 个")
        print(f"样本数: {len(merged_df)} 个")
        
        return merged_df
    
    def remove_high_nan_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        移除高缺失值特征
        
        Args:
            df: 特征DataFrame
        
        Returns:
            处理后的DataFrame
        """
        print("\n" + "-" * 50)
        print("移除高缺失值特征")
        print("-" * 50)
        
        nan_ratio = df.isna().sum() / len(df)
        high_nan_features = nan_ratio[nan_ratio > self.config.max_nan_ratio].index.tolist()
        
        if high_nan_features:
            for feat in high_nan_features:
                self.removed_features[feat] = f"缺失值比例过高 ({nan_ratio[feat]:.2%})"
            df = df.drop(columns=high_nan_features)
            print(f"移除 {len(high_nan_features)} 个高缺失值特征")
        else:
            print("未发现高缺失值特征")
        
        return df
    
    def remove_low_variance_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        移除低方差特征
        
        Args:
            df: 特征DataFrame
        
        Returns:
            处理后的DataFrame
        """
        print("\n" + "-" * 50)
        print("移除低方差特征")
        print("-" * 50)
        
        std_values = df.std()
        zero_std_features = std_values[std_values < 1e-10].index.tolist()
        
        if zero_std_features:
            for feat in zero_std_features:
                self.removed_features[feat] = "方差为零"
            df = df.drop(columns=zero_std_features)
            print(f"移除 {len(zero_std_features)} 个零方差特征")
        else:
            print("未发现零方差特征")
        
        return df
    
    def calculate_correlation_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算特征相关性矩阵
        
        Args:
            df: 特征DataFrame
        
        Returns:
            相关性矩阵
        """
        print("\n" + "-" * 50)
        print("计算特征相关性矩阵")
        print("-" * 50)
        
        corr_matrix = df.corr()
        
        # 统计高相关性因子对
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr = corr_matrix.iloc[i, j]
                if abs(corr) > self.config.correlation_threshold:
                    high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr))
        
        print(f"发现 {len(high_corr_pairs)} 对高相关性因子 (|corr| > {self.config.correlation_threshold})")
        
        if high_corr_pairs:
            print("\n前10对高相关性因子:")
            for i, (f1, f2, corr) in enumerate(high_corr_pairs[:10]):
                print(f"  {i+1}. {f1} - {f2}: {corr:.3f}")
        
        return corr_matrix
    
    def remove_high_correlation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        移除高相关性特征
        
        Args:
            df: 特征DataFrame
        
        Returns:
            处理后的DataFrame
        """
        print("\n" + "-" * 50)
        print("移除高相关性特征")
        print("-" * 50)
        
        corr_matrix = df.corr()
        
        # 找出需要移除的特征
        to_remove = set()
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr = abs(corr_matrix.iloc[i, j])
                if corr > self.config.correlation_threshold:
                    # 移除方差较小的特征
                    feat_i = corr_matrix.columns[i]
                    feat_j = corr_matrix.columns[j]
                    var_i = df[feat_i].var()
                    var_j = df[feat_j].var()
                    
                    if var_i < var_j:
                        to_remove.add(feat_i)
                        self.removed_features[feat_i] = f"与{feat_j}高相关 ({corr:.3f})"
                    else:
                        to_remove.add(feat_j)
                        self.removed_features[feat_j] = f"与{feat_i}高相关 ({corr:.3f})"
        
        if to_remove:
            df = df.drop(columns=list(to_remove))
            print(f"移除 {len(to_remove)} 个高相关性特征")
        else:
            print("未发现需要移除的高相关性特征")
        
        return df
    
    def calculate_vif(self, df: pd.DataFrame) -> pd.Series:
        """
        计算方差膨胀因子 (VIF)
        
        Args:
            df: 特征DataFrame
        
        Returns:
            VIF序列
        """
        print("\n" + "-" * 50)
        print("计算方差膨胀因子 (VIF)")
        print("-" * 50)
        
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        
        # 处理缺失值
        df_clean = df.dropna()
        
        if len(df_clean) < len(df.columns) + 1:
            print("警告: 样本数不足，无法计算VIF")
            return pd.Series()
        
        # 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_clean)
        
        # 计算VIF
        vif_values = []
        for i in range(X_scaled.shape[1]):
            try:
                vif = variance_inflation_factor(X_scaled, i)
                vif_values.append(vif)
            except:
                vif_values.append(np.inf)
        
        vif_series = pd.Series(vif_values, index=df.columns)
        
        # 统计高VIF特征
        high_vif = vif_series[vif_series > self.config.vif_threshold]
        print(f"发现 {len(high_vif)} 个高VIF特征 (VIF > {self.config.vif_threshold})")
        
        if len(high_vif) > 0:
            print("\n前10个高VIF特征:")
            for i, (feat, vif) in enumerate(high_vif.nlargest(10).items()):
                print(f"  {i+1}. {feat}: {vif:.2f}")
        
        return vif_series
    
    def remove_high_vif_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        移除高VIF特征
        
        Args:
            df: 特征DataFrame
        
        Returns:
            处理后的DataFrame
        """
        print("\n" + "-" * 50)
        print("移除高VIF特征")
        print("-" * 50)
        
        # 迭代移除高VIF特征
        max_iterations = 50
        iteration = 0
        
        while iteration < max_iterations:
            vif_series = self.calculate_vif(df)
            
            if vif_series.empty:
                break
            
            max_vif = vif_series.max()
            if max_vif <= self.config.vif_threshold:
                break
            
            # 移除VIF最大的特征
            max_vif_feature = vif_series.idxmax()
            self.removed_features[max_vif_feature] = f"VIF过高 ({max_vif:.2f})"
            df = df.drop(columns=[max_vif_feature])
            iteration += 1
            print(f"迭代 {iteration}: 移除 {max_vif_feature} (VIF={max_vif:.2f})")
        
        print(f"\n最终保留 {len(df.columns)} 个特征")
        
        return df
    
    def select_features_by_importance(self, df: pd.DataFrame, 
                                      importance_dict: Dict[str, float]) -> pd.DataFrame:
        """
        根据特征重要性筛选特征
        
        Args:
            df: 特征DataFrame
            importance_dict: 特征重要性字典
        
        Returns:
            筛选后的DataFrame
        """
        print("\n" + "-" * 50)
        print("根据特征重要性筛选")
        print("-" * 50)
        
        # 过滤存在的特征
        existing_features = [f for f in importance_dict.keys() if f in df.columns]
        importance_series = pd.Series({f: importance_dict[f] for f in existing_features})
        
        # 按重要性排序
        importance_series = importance_series.sort_values(ascending=False)
        
        # 筛选
        if self.config.top_k_features > 0:
            selected = importance_series.head(self.config.top_k_features).index.tolist()
        else:
            selected = importance_series[importance_series > self.config.importance_threshold].index.tolist()
        
        # 记录被移除的特征
        removed = set(df.columns) - set(selected)
        for feat in removed:
            if feat in importance_dict:
                self.removed_features[feat] = f"重要性过低 ({importance_dict[feat]:.6f})"
            else:
                self.removed_features[feat] = "无重要性数据"
        
        df = df[selected]
        self.selected_features = selected
        
        print(f"保留 {len(selected)} 个重要特征")
        print(f"\n前10个重要特征:")
        for i, feat in enumerate(selected[:10]):
            imp = importance_dict.get(feat, 0)
            print(f"  {i+1}. {feat}: {imp:.6f}")
        
        return df
    
    def apply_pca(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, PCA]:
        """
        应用PCA降维
        
        Args:
            df: 特征DataFrame
        
        Returns:
            (降维后的DataFrame, PCA对象)
        """
        print("\n" + "-" * 50)
        print("PCA降维")
        print("-" * 50)
        
        # 处理缺失值
        df_clean = df.dropna()
        
        # 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_clean)
        
        # PCA
        pca = PCA(n_components=self.config.pca_variance_ratio)
        X_pca = pca.fit_transform(X_scaled)
        
        print(f"原始特征数: {df.shape[1]}")
        print(f"降维后特征数: {X_pca.shape[1]}")
        print(f"累计方差解释比例: {sum(pca.explained_variance_ratio_):.2%}")
        
        # 创建DataFrame
        pca_columns = [f"PC{i+1}" for i in range(X_pca.shape[1])]
        pca_df = pd.DataFrame(X_pca, index=df_clean.index, columns=pca_columns)
        
        self.scaler = scaler
        self.pca = pca
        
        return pca_df, pca
    
    def process_features(self, alpha158_df: pd.DataFrame,
                        financial_df: Optional[pd.DataFrame] = None,
                        alternative_df: Optional[pd.DataFrame] = None,
                        importance_dict: Optional[Dict[str, float]] = None) -> pd.DataFrame:
        """
        完整的特征处理流程
        
        Args:
            alpha158_df: Alpha158因子DataFrame
            financial_df: 财务因子DataFrame
            alternative_df: 另类因子DataFrame
            importance_dict: 特征重要性字典
        
        Returns:
            处理后的特征DataFrame
        """
        print("=" * 60)
        print("特征融合与降维流程")
        print("=" * 60)
        
        # 1. 融合特征
        merged_df = self.merge_features(alpha158_df, financial_df, alternative_df)
        
        # 2. 移除高缺失值特征
        merged_df = self.remove_high_nan_features(merged_df)
        
        # 3. 移除低方差特征
        merged_df = self.remove_low_variance_features(merged_df)
        
        # 4. 填充缺失值
        merged_df = merged_df.fillna(merged_df.median())
        merged_df = merged_df.fillna(0)
        
        # 5. 移除高相关性特征
        merged_df = self.remove_high_correlation_features(merged_df)
        
        # 6. 根据重要性筛选（如果提供了重要性字典）
        if importance_dict:
            merged_df = self.select_features_by_importance(merged_df, importance_dict)
        
        # 7. PCA降维（可选）
        if self.config.use_pca:
            merged_df, self.pca = self.apply_pca(merged_df)
        
        # 8. 标准化
        if self.config.standardize:
            self.scaler = StandardScaler()
            scaled_values = self.scaler.fit_transform(merged_df)
            merged_df = pd.DataFrame(scaled_values, index=merged_df.index, columns=merged_df.columns)
        
        # 输出结果
        print("\n" + "=" * 60)
        print("特征处理完成")
        print("=" * 60)
        print(f"最终特征数: {len(merged_df.columns)}")
        print(f"样本数: {len(merged_df)}")
        print(f"被移除的特征数: {len(self.removed_features)}")
        
        return merged_df
    
    def get_feature_summary(self) -> pd.DataFrame:
        """
        获取特征处理摘要
        
        Returns:
            摘要DataFrame
        """
        summary_data = []
        
        for feat, reason in self.removed_features.items():
            summary_data.append({
                "feature": feat,
                "status": "removed",
                "reason": reason
            })
        
        for feat in self.selected_features:
            summary_data.append({
                "feature": feat,
                "status": "selected",
                "reason": "通过筛选"
            })
        
        return pd.DataFrame(summary_data)


def generate_sample_features(n_samples: int = 1000, n_alpha158: int = 158, 
                            n_financial: int = 30, n_alternative: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    生成样本特征数据用于测试
    
    Args:
        n_samples: 样本数
        n_alpha158: Alpha158因子数
        n_financial: 财务因子数
        n_alternative: 另类因子数
    
    Returns:
        (alpha158_df, financial_df, alternative_df)
    """
    np.random.seed(42)
    
    # 生成日期
    dates = pd.date_range(start='2020-01-01', periods=n_samples, freq='B')
    
    # Alpha158因子
    alpha158_data = np.random.randn(n_samples, n_alpha158)
    alpha158_columns = [f"ALPHA158_{i}" for i in range(n_alpha158)]
    alpha158_df = pd.DataFrame(alpha158_data, index=dates, columns=alpha158_columns)
    
    # 添加一些高相关性特征
    alpha158_df['ALPHA158_CORR1'] = alpha158_df['ALPHA158_0'] * 0.95 + np.random.randn(n_samples) * 0.1
    alpha158_df['ALPHA158_CORR2'] = alpha158_df['ALPHA158_1'] * 0.92 + np.random.randn(n_samples) * 0.15
    
    # 财务因子
    financial_data = np.random.randn(n_samples, n_financial)
    financial_columns = [f"FIN_{i}" for i in range(n_financial)]
    financial_df = pd.DataFrame(financial_data, index=dates, columns=financial_columns)
    
    # 另类因子
    alternative_data = np.random.randn(n_samples, n_alternative)
    alternative_columns = [f"ALT_{i}" for i in range(n_alternative)]
    alternative_df = pd.DataFrame(alternative_data, index=dates, columns=alternative_columns)
    
    # 添加一些缺失值
    for df in [alpha158_df, financial_df, alternative_df]:
        nan_mask = np.random.random(df.shape) < 0.01
        df.values[nan_mask] = np.nan
    
    return alpha158_df, financial_df, alternative_df


if __name__ == "__main__":
    """测试代码"""
    print("=" * 60)
    print("特征融合与降维模块测试")
    print("=" * 60)
    
    # 生成测试数据
    alpha158_df, financial_df, alternative_df = generate_sample_features(1000)
    
    print(f"\n生成测试数据:")
    print(f"  Alpha158因子: {alpha158_df.shape}")
    print(f"  财务因子: {financial_df.shape}")
    print(f"  另类因子: {alternative_df.shape}")
    
    # 创建特征融合器
    config = FeatureFusionConfig(
        correlation_threshold=0.9,
        vif_threshold=10.0,
        top_k_features=100,
        use_pca=False
    )
    fusion = FeatureFusion(config)
    
    # 执行特征处理
    processed_df = fusion.process_features(
        alpha158_df=alpha158_df,
        financial_df=financial_df,
        alternative_df=alternative_df
    )
    
    # 获取摘要
    print("\n" + "=" * 60)
    print("特征处理摘要")
    print("=" * 60)
    summary_df = fusion.get_feature_summary()
    
    print("\n被移除的特征 (前20个):")
    removed = summary_df[summary_df['status'] == 'removed'].head(20)
    for _, row in removed.iterrows():
        print(f"  {row['feature']}: {row['reason']}")
    
    print("\n" + "=" * 60)
    print("测试完成!")
