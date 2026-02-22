#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
特征标准化处理模块
实现因子数据的预处理和标准化方法

包含以下功能：
1. 去极值处理 (Winsorize)
   - MAD方法 (Median Absolute Deviation)
   - 3σ方法 (Three Sigma)
   - 百分位方法 (Percentile)

2. 缺失值处理
   - 前值填充 (Forward Fill)
   - 均值填充 (Mean Fill)
   - 行业均值填充 (Industry Mean Fill)
   - 插值填充 (Interpolation)

3. 标准化方法
   - Z-Score标准化
   - Min-Max标准化
   - Rank标准化

4. 中性化处理
   - 行业中性化
   - 市值中性化
   - 正交化处理
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from scipy import stats
import warnings

warnings.filterwarnings('ignore')


@dataclass
class NormalizationConfig:
    """特征标准化配置类"""
    
    # 去极值配置
    winsorize_method: str = "mad"  # mad, sigma, percentile
    winsorize_threshold: float = 3.0  # MAD方法默认3倍
    
    # 缺失值处理配置
    fillna_method: str = "ffill"  # ffill, mean, industry_mean, interpolate
    fillna_limit: int = 5  # 连续填充最大次数
    
    # 标准化配置
    normalize_method: str = "zscore"  # zscore, minmax, rank
    
    # 中性化配置
    industry_neutral: bool = False  # 是否行业中性化
    market_cap_neutral: bool = False  # 是否市值中性化
    
    # 行业分类配置
    industry_classification: str = "sw"  # sw(申万), zz(中信)


class FeatureNormalizer:
    """
    特征标准化处理器
    提供完整的因子预处理和标准化功能
    """
    
    def __init__(self, config: Optional[NormalizationConfig] = None):
        """
        初始化标准化处理器
        
        Args:
            config: 标准化配置对象
        """
        self.config = config or NormalizationConfig()
    
    # ==================== 去极值方法 ====================
    
    def winsorize_mad(self, data: np.ndarray, threshold: float = 3.0) -> np.ndarray:
        """
        MAD方法去极值 (Median Absolute Deviation)
        
        公式:
            MAD = median(|X - median(X)|)
            下界 = median(X) - threshold * MAD
            上界 = median(X) + threshold * MAD
        
        Args:
            data: 输入数据
            threshold: MAD倍数阈值
        
        Returns:
            处理后的数据
        """
        data = np.array(data, dtype=float)
        median = np.nanmedian(data)
        mad = np.nanmedian(np.abs(data - median))
        
        # 调整MAD系数使其与标准差一致
        mad_adjusted = mad * 1.4826
        
        lower_bound = median - threshold * mad_adjusted
        upper_bound = median + threshold * mad_adjusted
        
        result = np.clip(data, lower_bound, upper_bound)
        return result
    
    def winsorize_sigma(self, data: np.ndarray, threshold: float = 3.0) -> np.ndarray:
        """
        3σ方法去极值
        
        公式:
            下界 = mean(X) - threshold * std(X)
            上界 = mean(X) + threshold * std(X)
        
        Args:
            data: 输入数据
            threshold: 标准差倍数阈值
        
        Returns:
            处理后的数据
        """
        data = np.array(data, dtype=float)
        mean = np.nanmean(data)
        std = np.nanstd(data)
        
        lower_bound = mean - threshold * std
        upper_bound = mean + threshold * std
        
        result = np.clip(data, lower_bound, upper_bound)
        return result
    
    def winsorize_percentile(self, data: np.ndarray, 
                             lower_pct: float = 0.025, 
                             upper_pct: float = 0.975) -> np.ndarray:
        """
        百分位方法去极值
        
        Args:
            data: 输入数据
            lower_pct: 下分位数 (默认2.5%)
            upper_pct: 上分位数 (默认97.5%)
        
        Returns:
            处理后的数据
        """
        data = np.array(data, dtype=float)
        lower_bound = np.nanpercentile(data, lower_pct * 100)
        upper_bound = np.nanpercentile(data, upper_pct * 100)
        
        result = np.clip(data, lower_bound, upper_bound)
        return result
    
    def winsorize(self, data: np.ndarray, 
                  method: Optional[str] = None, 
                  threshold: Optional[float] = None) -> np.ndarray:
        """
        通用去极值方法
        
        Args:
            data: 输入数据
            method: 去极值方法 (mad, sigma, percentile)
            threshold: 阈值参数
        
        Returns:
            处理后的数据
        """
        method = method or self.config.winsorize_method
        threshold = threshold or self.config.winsorize_threshold
        
        if method == "mad":
            return self.winsorize_mad(data, threshold)
        elif method == "sigma":
            return self.winsorize_sigma(data, threshold)
        elif method == "percentile":
            return self.winsorize_percentile(data, 1 - threshold/100, threshold/100)
        else:
            raise ValueError(f"未知的去极值方法: {method}")
    
    # ==================== 缺失值处理方法 ====================
    
    def fillna_ffill(self, data: np.ndarray, limit: int = 5) -> np.ndarray:
        """
        前值填充
        
        Args:
            data: 输入数据
            limit: 最大连续填充次数
        
        Returns:
            填充后的数据
        """
        s = pd.Series(data)
        result = s.ffill(limit=limit).values
        return result
    
    def fillna_mean(self, data: np.ndarray) -> np.ndarray:
        """
        均值填充
        
        Args:
            data: 输入数据
        
        Returns:
            填充后的数据
        """
        data = np.array(data, dtype=float)
        mean_val = np.nanmean(data)
        result = np.where(np.isnan(data), mean_val, data)
        return result
    
    def fillna_industry_mean(self, data: np.ndarray, 
                             industry_labels: np.ndarray) -> np.ndarray:
        """
        行业均值填充
        
        Args:
            data: 输入数据
            industry_labels: 行业标签数组
        
        Returns:
            填充后的数据
        """
        data = np.array(data, dtype=float)
        result = data.copy()
        
        unique_industries = np.unique(industry_labels)
        for industry in unique_industries:
            mask = industry_labels == industry
            industry_mean = np.nanmean(data[mask])
            nan_mask = np.isnan(data) & mask
            result[nan_mask] = industry_mean
        
        return result
    
    def fillna_interpolate(self, data: np.ndarray, method: str = "linear") -> np.ndarray:
        """
        插值填充
        
        Args:
            data: 输入数据
            method: 插值方法 (linear, quadratic, cubic)
        
        Returns:
            填充后的数据
        """
        s = pd.Series(data)
        result = s.interpolate(method=method).values
        return result
    
    def fillna(self, data: np.ndarray, 
               method: Optional[str] = None,
               industry_labels: Optional[np.ndarray] = None) -> np.ndarray:
        """
        通用缺失值处理方法
        
        Args:
            data: 输入数据
            method: 填充方法
            industry_labels: 行业标签 (用于行业均值填充)
        
        Returns:
            填充后的数据
        """
        method = method or self.config.fillna_method
        
        if method == "ffill":
            return self.fillna_ffill(data, self.config.fillna_limit)
        elif method == "mean":
            return self.fillna_mean(data)
        elif method == "industry_mean":
            if industry_labels is None:
                raise ValueError("行业均值填充需要提供industry_labels参数")
            return self.fillna_industry_mean(data, industry_labels)
        elif method == "interpolate":
            return self.fillna_interpolate(data)
        else:
            raise ValueError(f"未知的缺失值处理方法: {method}")
    
    # ==================== 标准化方法 ====================
    
    def normalize_zscore(self, data: np.ndarray) -> np.ndarray:
        """
        Z-Score标准化
        
        公式: Z = (X - mean) / std
        
        Args:
            data: 输入数据
        
        Returns:
            标准化后的数据
        """
        data = np.array(data, dtype=float)
        mean = np.nanmean(data)
        std = np.nanstd(data)
        
        if std < 1e-10:
            return np.zeros_like(data)
        
        result = (data - mean) / std
        return result
    
    def normalize_minmax(self, data: np.ndarray, 
                         feature_range: Tuple[float, float] = (0, 1)) -> np.ndarray:
        """
        Min-Max标准化
        
        公式: X_scaled = (X - min) / (max - min) * (max_range - min_range) + min_range
        
        Args:
            data: 输入数据
            feature_range: 目标范围
        
        Returns:
            标准化后的数据
        """
        data = np.array(data, dtype=float)
        min_val = np.nanmin(data)
        max_val = np.nanmax(data)
        
        if max_val - min_val < 1e-10:
            return np.full_like(data, feature_range[0])
        
        result = (data - min_val) / (max_val - min_val)
        result = result * (feature_range[1] - feature_range[0]) + feature_range[0]
        return result
    
    def normalize_rank(self, data: np.ndarray) -> np.ndarray:
        """
        Rank标准化 (排名标准化)
        
        公式: Rank(X) / len(X)
        
        Args:
            data: 输入数据
        
        Returns:
            标准化后的数据
        """
        data = np.array(data, dtype=float)
        # 使用scipy的rankdata处理NaN
        valid_mask = ~np.isnan(data)
        result = np.full_like(data, np.nan)
        
        if np.sum(valid_mask) > 0:
            ranks = stats.rankdata(data[valid_mask])
            result[valid_mask] = ranks / np.sum(valid_mask)
        
        return result
    
    def normalize(self, data: np.ndarray, method: Optional[str] = None) -> np.ndarray:
        """
        通用标准化方法
        
        Args:
            data: 输入数据
            method: 标准化方法
        
        Returns:
            标准化后的数据
        """
        method = method or self.config.normalize_method
        
        if method == "zscore":
            return self.normalize_zscore(data)
        elif method == "minmax":
            return self.normalize_minmax(data)
        elif method == "rank":
            return self.normalize_rank(data)
        else:
            raise ValueError(f"未知的标准化方法: {method}")
    
    # ==================== 中性化方法 ====================
    
    def neutralize_industry(self, data: np.ndarray, 
                           industry_labels: np.ndarray) -> np.ndarray:
        """
        行业中性化
        
        方法: 减去行业均值
        
        Args:
            data: 输入数据
            industry_labels: 行业标签数组
        
        Returns:
            中性化后的数据
        """
        data = np.array(data, dtype=float)
        result = data.copy()
        
        unique_industries = np.unique(industry_labels)
        for industry in unique_industries:
            mask = industry_labels == industry
            industry_mean = np.nanmean(data[mask])
            result[mask] = data[mask] - industry_mean
        
        return result
    
    def neutralize_market_cap(self, data: np.ndarray, 
                              market_cap: np.ndarray) -> np.ndarray:
        """
        市值中性化
        
        方法: 对市值进行回归，取残差
        
        Args:
            data: 输入数据
            market_cap: 市值数组
        
        Returns:
            中性化后的数据
        """
        data = np.array(data, dtype=float)
        market_cap = np.array(market_cap, dtype=float)
        
        # 对市值取对数
        log_mc = np.log(market_cap + 1)
        
        # 线性回归
        valid_mask = ~np.isnan(data) & ~np.isnan(log_mc)
        if np.sum(valid_mask) < 2:
            return data
        
        x = log_mc[valid_mask]
        y = data[valid_mask]
        
        # 最小二乘回归
        slope, intercept = np.polyfit(x, y, 1)
        
        # 计算残差
        result = data.copy()
        result[valid_mask] = y - (slope * x + intercept)
        
        return result
    
    def neutralize(self, data: np.ndarray,
                   industry_labels: Optional[np.ndarray] = None,
                   market_cap: Optional[np.ndarray] = None) -> np.ndarray:
        """
        通用中性化方法
        
        Args:
            data: 输入数据
            industry_labels: 行业标签
            market_cap: 市值数据
        
        Returns:
            中性化后的数据
        """
        result = data.copy()
        
        if self.config.industry_neutral and industry_labels is not None:
            result = self.neutralize_industry(result, industry_labels)
        
        if self.config.market_cap_neutral and market_cap is not None:
            result = self.neutralize_market_cap(result, market_cap)
        
        return result
    
    # ==================== 综合处理方法 ====================
    
    def process_feature(self, data: np.ndarray,
                       industry_labels: Optional[np.ndarray] = None,
                       market_cap: Optional[np.ndarray] = None,
                       winsorize: bool = True,
                       fillna: bool = True,
                       normalize: bool = True,
                       neutralize: bool = True) -> np.ndarray:
        """
        综合特征处理流程
        
        处理顺序:
        1. 去极值
        2. 缺失值填充
        3. 中性化 (可选)
        4. 标准化
        
        Args:
            data: 输入数据
            industry_labels: 行业标签
            market_cap: 市值数据
            winsorize: 是否去极值
            fillna: 是否填充缺失值
            normalize: 是否标准化
            neutralize: 是否中性化
        
        Returns:
            处理后的数据
        """
        result = np.array(data, dtype=float)
        
        # 1. 去极值
        if winsorize:
            result = self.winsorize(result)
        
        # 2. 缺失值填充
        if fillna:
            result = self.fillna(result, industry_labels=industry_labels)
        
        # 3. 中性化
        if neutralize and (self.config.industry_neutral or self.config.market_cap_neutral):
            result = self.neutralize(result, industry_labels, market_cap)
        
        # 4. 标准化
        if normalize:
            result = self.normalize(result)
        
        return result
    
    def process_dataframe(self, df: pd.DataFrame,
                         feature_columns: Optional[List[str]] = None,
                         industry_column: Optional[str] = None,
                         market_cap_column: Optional[str] = None,
                         groupby_column: Optional[str] = None) -> pd.DataFrame:
        """
        处理DataFrame中的特征列
        
        Args:
            df: 输入DataFrame
            feature_columns: 需要处理的特征列名列表
            industry_column: 行业标签列名
            market_cap_column: 市值列名
            groupby_column: 分组列名 (如日期)，用于截面处理
        
        Returns:
            处理后的DataFrame
        """
        result_df = df.copy()
        
        # 如果没有指定特征列，处理所有数值列
        if feature_columns is None:
            feature_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # 获取行业和市值数据
        industry_labels = df[industry_column].values if industry_column else None
        market_cap = df[market_cap_column].values if market_cap_column else None
        
        # 如果有分组列，按组处理
        if groupby_column:
            for col in feature_columns:
                if col in result_df.columns:
                    # 按组进行截面标准化
                    result_df[col] = result_df.groupby(groupby_column)[col].transform(
                        lambda x: self.process_feature(
                            x.values,
                            industry_labels=df.loc[x.index, industry_column].values if industry_column else None,
                            market_cap=df.loc[x.index, market_cap_column].values if market_cap_column else None
                        )
                    )
        else:
            # 全局处理
            for col in feature_columns:
                if col in result_df.columns:
                    result_df[col] = self.process_feature(
                        result_df[col].values,
                        industry_labels=industry_labels,
                        market_cap=market_cap
                    )
        
        return result_df


class CrossSectionalNormalizer:
    """
    截面标准化处理器
    对每个时间截面的数据进行标准化处理
    """
    
    def __init__(self, config: Optional[NormalizationConfig] = None):
        """
        初始化截面标准化处理器
        
        Args:
            config: 标准化配置
        """
        self.config = config or NormalizationConfig()
        self.normalizer = FeatureNormalizer(config)
    
    def cs_zscore(self, df: pd.DataFrame, 
                  feature_columns: List[str],
                  date_column: str = "datetime") -> pd.DataFrame:
        """
        截面Z-Score标准化
        
        对每个时间截面的数据进行Z-Score标准化
        
        Args:
            df: 输入DataFrame，包含日期列和特征列
            feature_columns: 特征列名列表
            date_column: 日期列名
        
        Returns:
            标准化后的DataFrame
        """
        result_df = df.copy()
        
        for col in feature_columns:
            if col in result_df.columns:
                result_df[col] = result_df.groupby(date_column)[col].transform(
                    lambda x: self.normalizer.normalize_zscore(x.values)
                )
        
        return result_df
    
    def cs_rank(self, df: pd.DataFrame,
                feature_columns: List[str],
                date_column: str = "datetime") -> pd.DataFrame:
        """
        截面Rank标准化
        
        对每个时间截面的数据进行排名标准化
        
        Args:
            df: 输入DataFrame
            feature_columns: 特征列名列表
            date_column: 日期列名
        
        Returns:
            标准化后的DataFrame
        """
        result_df = df.copy()
        
        for col in feature_columns:
            if col in result_df.columns:
                result_df[col] = result_df.groupby(date_column)[col].transform(
                    lambda x: self.normalizer.normalize_rank(x.values)
                )
        
        return result_df
    
    def cs_neutralize(self, df: pd.DataFrame,
                      feature_columns: List[str],
                      date_column: str = "datetime",
                      industry_column: Optional[str] = None,
                      market_cap_column: Optional[str] = None) -> pd.DataFrame:
        """
        截面中性化
        
        对每个时间截面进行行业/市值中性化
        
        Args:
            df: 输入DataFrame
            feature_columns: 特征列名列表
            date_column: 日期列名
            industry_column: 行业列名
            market_cap_column: 市值列名
        
        Returns:
            中性化后的DataFrame
        """
        result_df = df.copy()
        
        for col in feature_columns:
            if col in result_df.columns:
                result_df[col] = result_df.groupby(date_column)[col].transform(
                    lambda x: self.normalizer.neutralize(
                        x.values,
                        industry_labels=df.loc[x.index, industry_column].values if industry_column else None,
                        market_cap=df.loc[x.index, market_cap_column].values if market_cap_column else None
                    )
                )
        
        return result_df


def compare_before_after(original: np.ndarray, 
                        processed: np.ndarray,
                        name: str = "Feature") -> Dict:
    """
    比较处理前后的数据统计特征
    
    Args:
        original: 原始数据
        processed: 处理后数据
        name: 特征名称
    
    Returns:
        统计对比字典
    """
    stats_dict = {
        "name": name,
        "original": {
            "mean": np.nanmean(original),
            "std": np.nanstd(original),
            "min": np.nanmin(original),
            "max": np.nanmax(original),
            "nan_count": np.sum(np.isnan(original)),
            "nan_ratio": np.mean(np.isnan(original)),
        },
        "processed": {
            "mean": np.nanmean(processed),
            "std": np.nanstd(processed),
            "min": np.nanmin(processed),
            "max": np.nanmax(processed),
            "nan_count": np.sum(np.isnan(processed)),
            "nan_ratio": np.mean(np.isnan(processed)),
        }
    }
    return stats_dict


if __name__ == "__main__":
    # 测试代码
    print("=" * 60)
    print("特征标准化处理模块测试")
    print("=" * 60)
    
    # 创建测试数据
    np.random.seed(42)
    data = np.random.randn(1000)
    # 添加一些极值
    data[0] = 100
    data[1] = -100
    # 添加一些缺失值
    data[10:15] = np.nan
    
    # 创建标准化处理器
    normalizer = FeatureNormalizer()
    
    print("\n原始数据统计:")
    print(f"  均值: {np.nanmean(data):.4f}")
    print(f"  标准差: {np.nanstd(data):.4f}")
    print(f"  最小值: {np.nanmin(data):.4f}")
    print(f"  最大值: {np.nanmax(data):.4f}")
    print(f"  缺失值数量: {np.sum(np.isnan(data))}")
    
    # 去极值
    winsorized = normalizer.winsorize(data, method="mad")
    print("\n去极值后统计 (MAD方法):")
    print(f"  均值: {np.nanmean(winsorized):.4f}")
    print(f"  标准差: {np.nanstd(winsorized):.4f}")
    print(f"  最小值: {np.nanmin(winsorized):.4f}")
    print(f"  最大值: {np.nanmax(winsorized):.4f}")
    
    # 填充缺失值
    filled = normalizer.fillna(winsorized, method="ffill")
    print("\n填充缺失值后统计:")
    print(f"  缺失值数量: {np.sum(np.isnan(filled))}")
    
    # 标准化
    normalized = normalizer.normalize(filled, method="zscore")
    print("\n标准化后统计 (Z-Score):")
    print(f"  均值: {np.nanmean(normalized):.4f}")
    print(f"  标准差: {np.nanstd(normalized):.4f}")
    print(f"  最小值: {np.nanmin(normalized):.4f}")
    print(f"  最大值: {np.nanmax(normalized):.4f}")
    
    print("\n" + "=" * 60)
    print("测试完成!")
