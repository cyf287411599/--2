#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Alpha158因子库计算模块
基于QLib官方Alpha158因子库实现，包含158个量价因子

因子分类：
1. K线形态因子 (KBar): 9个基础K线形态因子
2. 价格因子 (Price): 原始价格相关因子
3. 成交量因子 (Volume): 成交量相关因子
4. 滚动统计因子 (Rolling): 包含动量、波动率、情感等多类因子
   - 动量因子: ROC, MA, BETA
   - 波动率因子: STD, RESI, RSQR
   - 情感因子: RSV, RANK, CNTP, CNTN, CNTD
   - 成交量因子: VMA, VSTD, WVMA, VSUMP, VSUMN, VSUMD
   - 相关性因子: CORR, CORD
   - 其他因子: MAX, MIN, QTLU, QTLD, IMAX, IMIN, IMXD, SUMP, SUMN, SUMD

参考文献：
- QLib官方实现: qlib.contrib.data.loader.Alpha158DL
- 因子说明: https://guorn.com/static/upload/file/3/134065454575605.pdf
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
import warnings

warnings.filterwarnings('ignore')


@dataclass
class Alpha158Config:
    """Alpha158因子配置类"""
    
    # K线形态因子配置
    kbar: bool = True
    
    # 价格因子配置
    price_windows: List[int] = field(default_factory=lambda: [0])
    price_features: List[str] = field(default_factory=lambda: ["OPEN", "HIGH", "LOW", "VWAP"])
    
    # 成交量因子配置
    volume_windows: List[int] = field(default_factory=lambda: [0])
    
    # 滚动统计因子配置
    rolling_windows: List[int] = field(default_factory=lambda: [5, 10, 20, 30, 60])
    
    # 滚动因子包含列表 (None表示使用默认全部)
    rolling_include: Optional[List[str]] = None
    
    # 滚动因子排除列表
    rolling_exclude: List[str] = field(default_factory=list)
    
    # 是否使用VWAP (需要数据支持)
    use_vwap: bool = True


class Alpha158Calculator:
    """
    Alpha158因子计算器
    实现基于numpy/pandas的因子计算逻辑
    """
    
    def __init__(self, config: Optional[Alpha158Config] = None):
        """
        初始化因子计算器
        
        Args:
            config: 因子配置，如果为None则使用默认配置
        """
        self.config = config or Alpha158Config()
        
        # 定义所有可用的滚动因子
        self._rolling_operators = [
            "ROC", "MA", "STD", "BETA", "RSQR", "RESI",
            "MAX", "MIN", "QTLU", "QTLD", "RANK", "RSV",
            "IMAX", "IMIN", "IMXD", "CORR", "CORD",
            "CNTP", "CNTN", "CNTD", "SUMP", "SUMN", "SUMD",
            "VMA", "VSTD", "WVMA", "VSUMP", "VSUMN", "VSUMD"
        ]
    
    def _use_operator(self, name: str) -> bool:
        """判断是否使用某个滚动因子"""
        if name in self.config.rolling_exclude:
            return False
        if self.config.rolling_include is None:
            return True
        return name in self.config.rolling_include
    
    # ==================== K线形态因子 ====================
    
    def calc_kmid(self, close: np.ndarray, open_price: np.ndarray) -> np.ndarray:
        """
        KMID: K线中点位置
        公式: (close - open) / open
        含义: 收盘价相对开盘价的位置，正值表示阳线，负值表示阴线
        """
        return (close - open_price) / (open_price + 1e-12)
    
    def calc_klen(self, high: np.ndarray, low: np.ndarray, open_price: np.ndarray) -> np.ndarray:
        """
        KLEN: K线长度
        公式: (high - low) / open
        含义: K线的振幅，反映当日波动程度
        """
        return (high - low) / (open_price + 1e-12)
    
    def calc_kmid2(self, close: np.ndarray, open_price: np.ndarray, 
                   high: np.ndarray, low: np.ndarray) -> np.ndarray:
        """
        KMID2: K线实体相对位置
        公式: (close - open) / (high - low)
        含义: 实体占K线总长度的比例，反映多空力量对比
        """
        return (close - open_price) / (high - low + 1e-12)
    
    def calc_kup(self, high: np.ndarray, open_price: np.ndarray, 
                 close: np.ndarray) -> np.ndarray:
        """
        KUP: 上影线长度
        公式: (high - max(open, close)) / open
        含义: 上影线长度，反映上方抛压
        """
        return (high - np.maximum(open_price, close)) / (open_price + 1e-12)
    
    def calc_kup2(self, high: np.ndarray, open_price: np.ndarray, 
                  close: np.ndarray, low: np.ndarray) -> np.ndarray:
        """
        KUP2: 上影线相对位置
        公式: (high - max(open, close)) / (high - low)
        含义: 上影线占K线总长度的比例
        """
        return (high - np.maximum(open_price, close)) / (high - low + 1e-12)
    
    def calc_klow(self, open_price: np.ndarray, close: np.ndarray, 
                  low: np.ndarray) -> np.ndarray:
        """
        KLOW: 下影线长度
        公式: (min(open, close) - low) / open
        含义: 下影线长度，反映下方支撑
        """
        return (np.minimum(open_price, close) - low) / (open_price + 1e-12)
    
    def calc_klow2(self, open_price: np.ndarray, close: np.ndarray, 
                   high: np.ndarray, low: np.ndarray) -> np.ndarray:
        """
        KLOW2: 下影线相对位置
        公式: (min(open, close) - low) / (high - low)
        含义: 下影线占K线总长度的比例
        """
        return (np.minimum(open_price, close) - low) / (high - low + 1e-12)
    
    def calc_ksft(self, close: np.ndarray, high: np.ndarray, 
                  low: np.ndarray, open_price: np.ndarray) -> np.ndarray:
        """
        KSFT: K线偏移
        公式: (2 * close - high - low) / open
        含义: 收盘价相对K线中点的偏移
        """
        return (2 * close - high - low) / (open_price + 1e-12)
    
    def calc_ksft2(self, close: np.ndarray, high: np.ndarray, 
                   low: np.ndarray) -> np.ndarray:
        """
        KSFT2: K线偏移相对位置
        公式: (2 * close - high - low) / (high - low)
        含义: 收盘价相对K线中点的偏移比例
        """
        return (2 * close - high - low) / (high - low + 1e-12)
    
    # ==================== 滚动统计因子 ====================
    
    def _rolling_apply(self, data: np.ndarray, window: int, func) -> np.ndarray:
        """
        滚动窗口应用函数
        使用pandas的rolling方法实现高效计算
        """
        s = pd.Series(data)
        return s.rolling(window=window, min_periods=1).apply(func, raw=True).values
    
    def calc_roc(self, close: np.ndarray, window: int) -> np.ndarray:
        """
        ROC: 变化率 (Rate of Change)
        公式: Ref(close, window) / close
        含义: 过去window天的价格相对当前价格的比率
        """
        return np.roll(close, window) / (close + 1e-12)
    
    def calc_ma(self, close: np.ndarray, window: int) -> np.ndarray:
        """
        MA: 移动平均 (Moving Average)
        公式: Mean(close, window) / close
        含义: 过去window天的均价相对当前价格的比率
        """
        s = pd.Series(close)
        ma = s.rolling(window=window, min_periods=1).mean().values
        return ma / (close + 1e-12)
    
    def calc_std(self, close: np.ndarray, window: int) -> np.ndarray:
        """
        STD: 标准差 (Standard Deviation)
        公式: Std(close, window) / close
        含义: 过去window天价格的标准差，反映波动性
        """
        s = pd.Series(close)
        std = s.rolling(window=window, min_periods=1).std().values
        return std / (close + 1e-12)
    
    def calc_beta(self, close: np.ndarray, window: int) -> np.ndarray:
        """
        BETA: 线性回归斜率
        公式: Slope(close, window) / close
        含义: 过去window天价格趋势的斜率，反映价格变化速度
        """
        s = pd.Series(close)
        # 使用线性回归计算斜率
        x = np.arange(window)
        results = []
        for i in range(len(close)):
            if i < window - 1:
                y = close[:i+1]
                x_adj = np.arange(len(y))
            else:
                y = close[i-window+1:i+1]
                x_adj = x
            if len(y) < 2:
                results.append(0)
            else:
                slope = np.polyfit(x_adj, y, 1)[0]
                results.append(slope)
        return np.array(results) / (close + 1e-12)
    
    def calc_rsqr(self, close: np.ndarray, window: int) -> np.ndarray:
        """
        RSQR: R方值 (R-Square)
        公式: Rsquare(close, window)
        含义: 线性回归的R方值，反映趋势的线性程度
        """
        s = pd.Series(close)
        results = []
        x = np.arange(window)
        for i in range(len(close)):
            if i < window - 1:
                y = close[:i+1]
                x_adj = np.arange(len(y))
            else:
                y = close[i-window+1:i+1]
                x_adj = x
            if len(y) < 2:
                results.append(0)
            else:
                corr = np.corrcoef(x_adj, y)[0, 1]
                results.append(corr ** 2)
        return np.array(results)
    
    def calc_resi(self, close: np.ndarray, window: int) -> np.ndarray:
        """
        RESI: 残差 (Residual)
        公式: Resi(close, window) / close
        含义: 线性回归残差，反映价格偏离趋势的程度
        """
        results = []
        x = np.arange(window)
        for i in range(len(close)):
            if i < window - 1:
                y = close[:i+1]
                x_adj = np.arange(len(y))
            else:
                y = close[i-window+1:i+1]
                x_adj = x
            if len(y) < 2:
                results.append(0)
            else:
                coef = np.polyfit(x_adj, y, 1)
                y_pred = np.polyval(coef, x_adj)
                resi = y[-1] - y_pred[-1]
                results.append(resi)
        return np.array(results) / (close + 1e-12)
    
    def calc_max(self, high: np.ndarray, close: np.ndarray, window: int) -> np.ndarray:
        """
        MAX: 最高价最大值
        公式: Max(high, window) / close
        含义: 过去window天的最高价相对当前价格
        """
        s = pd.Series(high)
        max_val = s.rolling(window=window, min_periods=1).max().values
        return max_val / (close + 1e-12)
    
    def calc_min(self, low: np.ndarray, close: np.ndarray, window: int) -> np.ndarray:
        """
        MIN: 最低价最小值
        公式: Min(low, window) / close
        含义: 过去window天的最低价相对当前价格
        """
        s = pd.Series(low)
        min_val = s.rolling(window=window, min_periods=1).min().values
        return min_val / (close + 1e-12)
    
    def calc_qtlu(self, close: np.ndarray, window: int) -> np.ndarray:
        """
        QTLU: 上分位数 (Upper Quantile)
        公式: Quantile(close, window, 0.8) / close
        含义: 过去window天价格的80%分位数
        """
        s = pd.Series(close)
        qtl = s.rolling(window=window, min_periods=1).quantile(0.8).values
        return qtl / (close + 1e-12)
    
    def calc_qtld(self, close: np.ndarray, window: int) -> np.ndarray:
        """
        QTLD: 下分位数 (Lower Quantile)
        公式: Quantile(close, window, 0.2) / close
        含义: 过去window天价格的20%分位数
        """
        s = pd.Series(close)
        qtl = s.rolling(window=window, min_periods=1).quantile(0.2).values
        return qtl / (close + 1e-12)
    
    def calc_rank(self, close: np.ndarray, window: int) -> np.ndarray:
        """
        RANK: 排名百分比
        公式: Rank(close, window)
        含义: 当前价格在过去window天价格中的排名百分位
        """
        s = pd.Series(close)
        results = []
        for i in range(len(close)):
            if i < window - 1:
                window_data = close[:i+1]
            else:
                window_data = close[i-window+1:i+1]
            rank = (np.sum(window_data <= close[i]) - 1) / (len(window_data) - 1 + 1e-12)
            results.append(rank)
        return np.array(results)
    
    def calc_rsv(self, close: np.ndarray, high: np.ndarray, 
                 low: np.ndarray, window: int) -> np.ndarray:
        """
        RSV: 相对强弱值 (Relative Strength Value)
        公式: (close - Min(low, window)) / (Max(high, window) - Min(low, window))
        含义: 当前价格在过去window天价格区间中的相对位置
        """
        s_high = pd.Series(high)
        s_low = pd.Series(low)
        max_high = s_high.rolling(window=window, min_periods=1).max().values
        min_low = s_low.rolling(window=window, min_periods=1).min().values
        return (close - min_low) / (max_high - min_low + 1e-12)
    
    def calc_imax(self, high: np.ndarray, window: int) -> np.ndarray:
        """
        IMAX: 最高价出现时间
        公式: IdxMax(high, window) / window
        含义: 过去window天内最高价出现的时间距今天数比例
        """
        results = []
        for i in range(len(high)):
            if i < window - 1:
                window_data = high[:i+1]
            else:
                window_data = high[i-window+1:i+1]
            idx_max = len(window_data) - 1 - np.argmax(window_data)
            results.append(idx_max / window)
        return np.array(results)
    
    def calc_imin(self, low: np.ndarray, window: int) -> np.ndarray:
        """
        IMIN: 最低价出现时间
        公式: IdxMin(low, window) / window
        含义: 过去window天内最低价出现的时间距今天数比例
        """
        results = []
        for i in range(len(low)):
            if i < window - 1:
                window_data = low[:i+1]
            else:
                window_data = low[i-window+1:i+1]
            idx_min = len(window_data) - 1 - np.argmin(window_data)
            results.append(idx_min / window)
        return np.array(results)
    
    def calc_imxd(self, high: np.ndarray, low: np.ndarray, window: int) -> np.ndarray:
        """
        IMXD: 最高价与最低价时间差
        公式: (IdxMax(high, window) - IdxMin(low, window)) / window
        含义: 最高价和最低价出现时间的差值，反映趋势方向
        """
        imax = self.calc_imax(high, window)
        imin = self.calc_imin(low, window)
        return (imax - imin) / window
    
    def calc_corr(self, close: np.ndarray, volume: np.ndarray, window: int) -> np.ndarray:
        """
        CORR: 价格与成交量相关性
        公式: Corr(close, Log(volume+1), window)
        含义: 过去window天价格与对数成交量的相关系数
        """
        log_vol = np.log(volume + 1)
        s_close = pd.Series(close)
        s_vol = pd.Series(log_vol)
        corr = s_close.rolling(window=window, min_periods=1).corr(s_vol).values
        return corr
    
    def calc_cord(self, close: np.ndarray, volume: np.ndarray, window: int) -> np.ndarray:
        """
        CORD: 价格变化与成交量变化相关性
        公式: Corr(close/Ref(close,1), Log(volume/Ref(volume,1)+1), window)
        含义: 价格变化率与成交量变化率的相关性
        """
        close_ret = np.roll(close, 1) / (close + 1e-12)
        vol_ret = np.log(np.roll(volume, 1) / (volume + 1e-12) + 1)
        s_close = pd.Series(close_ret)
        s_vol = pd.Series(vol_ret)
        corr = s_close.rolling(window=window, min_periods=1).corr(s_vol).values
        return corr
    
    def calc_cntp(self, close: np.ndarray, window: int) -> np.ndarray:
        """
        CNTP: 上涨天数占比
        公式: Mean(close > Ref(close, 1), window)
        含义: 过去window天内上涨天数占比
        """
        up = (close > np.roll(close, 1)).astype(float)
        s = pd.Series(up)
        return s.rolling(window=window, min_periods=1).mean().values
    
    def calc_cntn(self, close: np.ndarray, window: int) -> np.ndarray:
        """
        CNTN: 下跌天数占比
        公式: Mean(close < Ref(close, 1), window)
        含义: 过去window天内下跌天数占比
        """
        down = (close < np.roll(close, 1)).astype(float)
        s = pd.Series(down)
        return s.rolling(window=window, min_periods=1).mean().values
    
    def calc_cntd(self, close: np.ndarray, window: int) -> np.ndarray:
        """
        CNTD: 上涨下跌天数差
        公式: Mean(close > Ref(close, 1), window) - Mean(close < Ref(close, 1), window)
        含义: 上涨天数占比与下跌天数占比的差值
        """
        return self.calc_cntp(close, window) - self.calc_cntn(close, window)
    
    def calc_sump(self, close: np.ndarray, window: int) -> np.ndarray:
        """
        SUMP: 上涨幅度占比
        公式: Sum(Max(close-Ref(close,1), 0), window) / Sum(Abs(close-Ref(close,1)), window)
        含义: 类似RSI，上涨幅度占总变化幅度的比例
        """
        change = close - np.roll(close, 1)
        up = np.maximum(change, 0)
        abs_change = np.abs(change)
        s_up = pd.Series(up)
        s_abs = pd.Series(abs_change)
        sum_up = s_up.rolling(window=window, min_periods=1).sum().values
        sum_abs = s_abs.rolling(window=window, min_periods=1).sum().values
        return sum_up / (sum_abs + 1e-12)
    
    def calc_sumn(self, close: np.ndarray, window: int) -> np.ndarray:
        """
        SUMN: 下跌幅度占比
        公式: Sum(Max(Ref(close,1)-close, 0), window) / Sum(Abs(close-Ref(close,1)), window)
        含义: 类似RSI，下跌幅度占总变化幅度的比例
        """
        change = np.roll(close, 1) - close
        down = np.maximum(change, 0)
        abs_change = np.abs(close - np.roll(close, 1))
        s_down = pd.Series(down)
        s_abs = pd.Series(abs_change)
        sum_down = s_down.rolling(window=window, min_periods=1).sum().values
        sum_abs = s_abs.rolling(window=window, min_periods=1).sum().values
        return sum_down / (sum_abs + 1e-12)
    
    def calc_sumd(self, close: np.ndarray, window: int) -> np.ndarray:
        """
        SUMD: 上涨下跌幅度差
        公式: (Sum(up, window) - Sum(down, window)) / Sum(abs_change, window)
        含义: 类似RSI，上涨与下跌幅度的差值占比
        """
        return self.calc_sump(close, window) - self.calc_sumn(close, window)
    
    # ==================== 成交量因子 ====================
    
    def calc_vma(self, volume: np.ndarray, window: int) -> np.ndarray:
        """
        VMA: 成交量移动平均
        公式: Mean(volume, window) / volume
        含义: 过去window天平均成交量相对当前成交量
        """
        s = pd.Series(volume)
        ma = s.rolling(window=window, min_periods=1).mean().values
        return ma / (volume + 1e-12)
    
    def calc_vstd(self, volume: np.ndarray, window: int) -> np.ndarray:
        """
        VSTD: 成交量标准差
        公式: Std(volume, window) / volume
        含义: 过去window天成交量的波动性
        """
        s = pd.Series(volume)
        std = s.rolling(window=window, min_periods=1).std().values
        return std / (volume + 1e-12)
    
    def calc_wvma(self, close: np.ndarray, volume: np.ndarray, window: int) -> np.ndarray:
        """
        WVMA: 成交量加权价格波动
        公式: Std(Abs(close/Ref(close,1)-1)*volume, window) / Mean(Abs(close/Ref(close,1)-1)*volume, window)
        含义: 成交量加权的价格波动率
        """
        ret = np.abs(close / np.roll(close, 1) - 1) * volume
        s_ret = pd.Series(ret)
        std = s_ret.rolling(window=window, min_periods=1).std().values
        mean = s_ret.rolling(window=window, min_periods=1).mean().values
        return std / (mean + 1e-12)
    
    def calc_vsump(self, volume: np.ndarray, window: int) -> np.ndarray:
        """
        VSUMP: 成交量增加占比
        公式: Sum(Max(volume-Ref(volume,1), 0), window) / Sum(Abs(volume-Ref(volume,1)), window)
        含义: 成交量增加幅度占总变化幅度的比例
        """
        change = volume - np.roll(volume, 1)
        up = np.maximum(change, 0)
        abs_change = np.abs(change)
        s_up = pd.Series(up)
        s_abs = pd.Series(abs_change)
        sum_up = s_up.rolling(window=window, min_periods=1).sum().values
        sum_abs = s_abs.rolling(window=window, min_periods=1).sum().values
        return sum_up / (sum_abs + 1e-12)
    
    def calc_vsumn(self, volume: np.ndarray, window: int) -> np.ndarray:
        """
        VSUMN: 成交量减少占比
        公式: Sum(Max(Ref(volume,1)-volume, 0), window) / Sum(Abs(volume-Ref(volume,1)), window)
        含义: 成交量减少幅度占总变化幅度的比例
        """
        change = np.roll(volume, 1) - volume
        down = np.maximum(change, 0)
        abs_change = np.abs(volume - np.roll(volume, 1))
        s_down = pd.Series(down)
        s_abs = pd.Series(abs_change)
        sum_down = s_down.rolling(window=window, min_periods=1).sum().values
        sum_abs = s_abs.rolling(window=window, min_periods=1).sum().values
        return sum_down / (sum_abs + 1e-12)
    
    def calc_vsumd(self, volume: np.ndarray, window: int) -> np.ndarray:
        """
        VSUMD: 成交量增减差
        公式: (Sum(volume_up, window) - Sum(volume_down, window)) / Sum(abs_volume_change, window)
        含义: 成交量增加与减少的差值占比
        """
        return self.calc_vsump(volume, window) - self.calc_vsumn(volume, window)


class Alpha158:
    """
    Alpha158因子库类
    提供完整的因子计算接口，支持DataFrame输入输出
    """
    
    # 因子分类描述
    FACTOR_CATEGORIES = {
        "kbar": "K线形态因子 - 反映K线形态特征",
        "price": "价格因子 - 原始价格相关特征",
        "volume": "成交量因子 - 成交量相关特征",
        "rolling": "滚动统计因子 - 动量、波动率、情感等多类因子"
    }
    
    # K线因子名称列表
    KBAR_FACTORS = ["KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2"]
    
    # 滚动因子名称列表
    ROLLING_FACTORS = [
        "ROC", "MA", "STD", "BETA", "RSQR", "RESI",
        "MAX", "MIN", "QTLU", "QTLD", "RANK", "RSV",
        "IMAX", "IMIN", "IMXD", "CORR", "CORD",
        "CNTP", "CNTN", "CNTD", "SUMP", "SUMN", "SUMD",
        "VMA", "VSTD", "WVMA", "VSUMP", "VSUMN", "VSUMD"
    ]
    
    def __init__(self, config: Optional[Alpha158Config] = None):
        """
        初始化Alpha158因子库
        
        Args:
            config: 因子配置对象
        """
        self.config = config or Alpha158Config()
        self.calculator = Alpha158Calculator(self.config)
    
    def get_factor_names(self) -> List[str]:
        """
        获取所有因子名称列表
        
        Returns:
            因子名称列表
        """
        names = []
        
        # K线形态因子
        if self.config.kbar:
            names.extend(self.KBAR_FACTORS)
        
        # 价格因子
        for field in self.config.price_features:
            field_lower = field.lower()
            for d in self.config.price_windows:
                names.append(f"{field_upper}{d}" if (field_upper := field.upper()) else f"{field_lower.upper()}{d}")
        
        # 成交量因子
        for d in self.config.volume_windows:
            names.append(f"VOLUME{d}")
        
        # 滚动统计因子
        for op in self.ROLLING_FACTORS:
            if self.calculator._use_operator(op):
                for w in self.config.rolling_windows:
                    names.append(f"{op}{w}")
        
        return names
    
    def get_factor_count(self) -> int:
        """
        获取因子总数
        
        Returns:
            因子数量
        """
        return len(self.get_factor_names())
    
    def calc_all_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算所有Alpha158因子
        
        Args:
            df: 包含OHLCV数据的DataFrame，必须包含以下列：
                - open: 开盘价
                - close: 收盘价
                - high: 最高价
                - low: 最低价
                - volume: 成交量
                - vwap: 成交量加权平均价（可选）
        
        Returns:
            包含所有因子的DataFrame
        """
        # 提取基础数据
        open_price = df['open'].values
        close = df['close'].values
        high = df['high'].values
        low = df['low'].values
        volume = df['volume'].values
        
        # VWAP处理
        if 'vwap' in df.columns and self.config.use_vwap:
            vwap = df['vwap'].values
        else:
            # 如果没有VWAP，使用收盘价近似
            vwap = close
        
        # 结果字典
        factors = {}
        
        # 1. 计算K线形态因子
        if self.config.kbar:
            factors['KMID'] = self.calculator.calc_kmid(close, open_price)
            factors['KLEN'] = self.calculator.calc_klen(high, low, open_price)
            factors['KMID2'] = self.calculator.calc_kmid2(close, open_price, high, low)
            factors['KUP'] = self.calculator.calc_kup(high, open_price, close)
            factors['KUP2'] = self.calculator.calc_kup2(high, open_price, close, low)
            factors['KLOW'] = self.calculator.calc_klow(open_price, close, low)
            factors['KLOW2'] = self.calculator.calc_klow2(open_price, close, high, low)
            factors['KSFT'] = self.calculator.calc_ksft(close, high, low, open_price)
            factors['KSFT2'] = self.calculator.calc_ksft2(close, high, low)
        
        # 2. 计算价格因子
        for field in self.config.price_features:
            field_lower = field.lower()
            if field_lower == 'open':
                field_data = open_price
            elif field_lower == 'close':
                field_data = close
            elif field_lower == 'high':
                field_data = high
            elif field_lower == 'low':
                field_data = low
            elif field_lower == 'vwap':
                field_data = vwap
            else:
                continue
            
            for d in self.config.price_windows:
                if d == 0:
                    factors[f"{field.upper()}{d}"] = field_data / (close + 1e-12)
                else:
                    factors[f"{field.upper()}{d}"] = np.roll(field_data, d) / (close + 1e-12)
        
        # 3. 计算成交量因子
        for d in self.config.volume_windows:
            if d == 0:
                factors[f"VOLUME{d}"] = volume / (volume + 1e-12)
            else:
                factors[f"VOLUME{d}"] = np.roll(volume, d) / (volume + 1e-12)
        
        # 4. 计算滚动统计因子
        for w in self.config.rolling_windows:
            if self.calculator._use_operator("ROC"):
                factors[f"ROC{w}"] = self.calculator.calc_roc(close, w)
            if self.calculator._use_operator("MA"):
                factors[f"MA{w}"] = self.calculator.calc_ma(close, w)
            if self.calculator._use_operator("STD"):
                factors[f"STD{w}"] = self.calculator.calc_std(close, w)
            if self.calculator._use_operator("BETA"):
                factors[f"BETA{w}"] = self.calculator.calc_beta(close, w)
            if self.calculator._use_operator("RSQR"):
                factors[f"RSQR{w}"] = self.calculator.calc_rsqr(close, w)
            if self.calculator._use_operator("RESI"):
                factors[f"RESI{w}"] = self.calculator.calc_resi(close, w)
            if self.calculator._use_operator("MAX"):
                factors[f"MAX{w}"] = self.calculator.calc_max(high, close, w)
            if self.calculator._use_operator("MIN"):
                factors[f"MIN{w}"] = self.calculator.calc_min(low, close, w)
            if self.calculator._use_operator("QTLU"):
                factors[f"QTLU{w}"] = self.calculator.calc_qtlu(close, w)
            if self.calculator._use_operator("QTLD"):
                factors[f"QTLD{w}"] = self.calculator.calc_qtld(close, w)
            if self.calculator._use_operator("RANK"):
                factors[f"RANK{w}"] = self.calculator.calc_rank(close, w)
            if self.calculator._use_operator("RSV"):
                factors[f"RSV{w}"] = self.calculator.calc_rsv(close, high, low, w)
            if self.calculator._use_operator("IMAX"):
                factors[f"IMAX{w}"] = self.calculator.calc_imax(high, w)
            if self.calculator._use_operator("IMIN"):
                factors[f"IMIN{w}"] = self.calculator.calc_imin(low, w)
            if self.calculator._use_operator("IMXD"):
                factors[f"IMXD{w}"] = self.calculator.calc_imxd(high, low, w)
            if self.calculator._use_operator("CORR"):
                factors[f"CORR{w}"] = self.calculator.calc_corr(close, volume, w)
            if self.calculator._use_operator("CORD"):
                factors[f"CORD{w}"] = self.calculator.calc_cord(close, volume, w)
            if self.calculator._use_operator("CNTP"):
                factors[f"CNTP{w}"] = self.calculator.calc_cntp(close, w)
            if self.calculator._use_operator("CNTN"):
                factors[f"CNTN{w}"] = self.calculator.calc_cntn(close, w)
            if self.calculator._use_operator("CNTD"):
                factors[f"CNTD{w}"] = self.calculator.calc_cntd(close, w)
            if self.calculator._use_operator("SUMP"):
                factors[f"SUMP{w}"] = self.calculator.calc_sump(close, w)
            if self.calculator._use_operator("SUMN"):
                factors[f"SUMN{w}"] = self.calculator.calc_sumn(close, w)
            if self.calculator._use_operator("SUMD"):
                factors[f"SUMD{w}"] = self.calculator.calc_sumd(close, w)
            if self.calculator._use_operator("VMA"):
                factors[f"VMA{w}"] = self.calculator.calc_vma(volume, w)
            if self.calculator._use_operator("VSTD"):
                factors[f"VSTD{w}"] = self.calculator.calc_vstd(volume, w)
            if self.calculator._use_operator("WVMA"):
                factors[f"WVMA{w}"] = self.calculator.calc_wvma(close, volume, w)
            if self.calculator._use_operator("VSUMP"):
                factors[f"VSUMP{w}"] = self.calculator.calc_vsump(volume, w)
            if self.calculator._use_operator("VSUMN"):
                factors[f"VSUMN{w}"] = self.calculator.calc_vsumn(volume, w)
            if self.calculator._use_operator("VSUMD"):
                factors[f"VSUMD{w}"] = self.calculator.calc_vsumd(volume, w)
        
        # 构建结果DataFrame
        result_df = pd.DataFrame(factors, index=df.index)
        
        return result_df
    
    def get_factor_description(self, factor_name: str) -> str:
        """
        获取因子描述
        
        Args:
            factor_name: 因子名称
        
        Returns:
            因子描述字符串
        """
        descriptions = {
            # K线形态因子
            "KMID": "K线中点位置: (close - open) / open，反映K线阴阳",
            "KLEN": "K线长度: (high - low) / open，反映当日波动幅度",
            "KMID2": "K线实体相对位置: (close - open) / (high - low)，反映实体占比",
            "KUP": "上影线长度: (high - max(open, close)) / open，反映上方抛压",
            "KUP2": "上影线相对位置: (high - max(open, close)) / (high - low)",
            "KLOW": "下影线长度: (min(open, close) - low) / open，反映下方支撑",
            "KLOW2": "下影线相对位置: (min(open, close) - low) / (high - low)",
            "KSFT": "K线偏移: (2 * close - high - low) / open",
            "KSFT2": "K线偏移相对位置: (2 * close - high - low) / (high - low)",
            
            # 滚动因子
            "ROC": "变化率: 过去N天价格相对当前价格的比率",
            "MA": "移动平均: 过去N天均价相对当前价格",
            "STD": "标准差: 过去N天价格波动性",
            "BETA": "线性回归斜率: 过去N天价格趋势斜率",
            "RSQR": "R方值: 线性回归拟合优度",
            "RESI": "残差: 价格偏离趋势的程度",
            "MAX": "最高价最大值: 过去N天最高价相对当前价格",
            "MIN": "最低价最小值: 过去N天最低价相对当前价格",
            "QTLU": "上分位数: 过去N天价格的80%分位数",
            "QTLD": "下分位数: 过去N天价格的20%分位数",
            "RANK": "排名百分比: 当前价格在过去N天中的排名",
            "RSV": "相对强弱值: 当前价格在过去N天价格区间中的位置",
            "IMAX": "最高价出现时间: 过去N天最高价距今天数",
            "IMIN": "最低价出现时间: 过去N天最低价距今天数",
            "IMXD": "高低价时间差: 最高价与最低价出现时间的差值",
            "CORR": "价格成交量相关性: 价格与对数成交量的相关系数",
            "CORD": "价格成交量变化相关性: 价格变化率与成交量变化率的相关性",
            "CNTP": "上涨天数占比: 过去N天上涨天数比例",
            "CNTN": "下跌天数占比: 过去N天下跌天数比例",
            "CNTD": "涨跌天数差: 上涨与下跌天数占比的差值",
            "SUMP": "上涨幅度占比: 类似RSI，上涨幅度占比",
            "SUMN": "下跌幅度占比: 类似RSI，下跌幅度占比",
            "SUMD": "涨跌幅度差: 类似RSI，涨跌幅度差值",
            "VMA": "成交量移动平均: 过去N天平均成交量相对当前成交量",
            "VSTD": "成交量标准差: 过去N天成交量波动性",
            "WVMA": "成交量加权价格波动: 成交量加权的价格波动率",
            "VSUMP": "成交量增加占比: 成交量增加幅度占比",
            "VSUMN": "成交量减少占比: 成交量减少幅度占比",
            "VSUMD": "成交量增减差: 成交量增减差值占比",
        }
        
        # 处理带窗口后缀的因子名
        base_name = ''.join([c for c in factor_name if not c.isdigit()])
        return descriptions.get(base_name, f"未知因子: {factor_name}")


def get_qlib_expression_config(config: Optional[Alpha158Config] = None) -> Tuple[List[str], List[str]]:
    """
    获取QLib表达式配置
    用于QLib的DataLoader配置
    
    Args:
        config: 因子配置
    
    Returns:
        (fields, names): 因子表达式列表和因子名称列表
    """
    config = config or Alpha158Config()
    fields = []
    names = []
    
    # K线形态因子
    if config.kbar:
        fields += [
            "($close-$open)/$open",
            "($high-$low)/$open",
            "($close-$open)/($high-$low+1e-12)",
            "($high-Greater($open, $close))/$open",
            "($high-Greater($open, $close))/($high-$low+1e-12)",
            "(Less($open, $close)-$low)/$open",
            "(Less($open, $close)-$low)/($high-$low+1e-12)",
            "(2*$close-$high-$low)/$open",
            "(2*$close-$high-$low)/($high-$low+1e-12)",
        ]
        names += ["KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2"]
    
    # 价格因子
    for field in config.price_features:
        field_lower = field.lower()
        for d in config.price_windows:
            if d != 0:
                fields.append(f"Ref(${field_lower}, {d})/$close")
            else:
                fields.append(f"${field_lower}/$close")
            names.append(f"{field.upper()}{d}")
    
    # 成交量因子
    for d in config.volume_windows:
        if d != 0:
            fields.append(f"Ref($volume, {d})/($volume+1e-12)")
        else:
            fields.append("$volume/($volume+1e-12)")
        names.append(f"VOLUME{d}")
    
    # 滚动统计因子
    def use(x):
        return x not in config.rolling_exclude and (config.rolling_include is None or x in config.rolling_include)
    
    for w in config.rolling_windows:
        if use("ROC"):
            fields.append(f"Ref($close, {w})/$close")
            names.append(f"ROC{w}")
        if use("MA"):
            fields.append(f"Mean($close, {w})/$close")
            names.append(f"MA{w}")
        if use("STD"):
            fields.append(f"Std($close, {w})/$close")
            names.append(f"STD{w}")
        if use("BETA"):
            fields.append(f"Slope($close, {w})/$close")
            names.append(f"BETA{w}")
        if use("RSQR"):
            fields.append(f"Rsquare($close, {w})")
            names.append(f"RSQR{w}")
        if use("RESI"):
            fields.append(f"Resi($close, {w})/$close")
            names.append(f"RESI{w}")
        if use("MAX"):
            fields.append(f"Max($high, {w})/$close")
            names.append(f"MAX{w}")
        if use("MIN"):
            fields.append(f"Min($low, {w})/$close")
            names.append(f"MIN{w}")
        if use("QTLU"):
            fields.append(f"Quantile($close, {w}, 0.8)/$close")
            names.append(f"QTLU{w}")
        if use("QTLD"):
            fields.append(f"Quantile($close, {w}, 0.2)/$close")
            names.append(f"QTLD{w}")
        if use("RANK"):
            fields.append(f"Rank($close, {w})")
            names.append(f"RANK{w}")
        if use("RSV"):
            fields.append(f"($close-Min($low, {w}))/(Max($high, {w})-Min($low, {w})+1e-12)")
            names.append(f"RSV{w}")
        if use("IMAX"):
            fields.append(f"IdxMax($high, {w})/{w}")
            names.append(f"IMAX{w}")
        if use("IMIN"):
            fields.append(f"IdxMin($low, {w})/{w}")
            names.append(f"IMIN{w}")
        if use("IMXD"):
            fields.append(f"(IdxMax($high, {w})-IdxMin($low, {w}))/{w}")
            names.append(f"IMXD{w}")
        if use("CORR"):
            fields.append(f"Corr($close, Log($volume+1), {w})")
            names.append(f"CORR{w}")
        if use("CORD"):
            fields.append(f"Corr($close/Ref($close,1), Log($volume/Ref($volume, 1)+1), {w})")
            names.append(f"CORD{w}")
        if use("CNTP"):
            fields.append(f"Mean($close>Ref($close, 1), {w})")
            names.append(f"CNTP{w}")
        if use("CNTN"):
            fields.append(f"Mean($close<Ref($close, 1), {w})")
            names.append(f"CNTN{w}")
        if use("CNTD"):
            fields.append(f"Mean($close>Ref($close, 1), {w})-Mean($close<Ref($close, 1), {w})")
            names.append(f"CNTD{w}")
        if use("SUMP"):
            fields.append(f"Sum(Greater($close-Ref($close, 1), 0), {w})/(Sum(Abs($close-Ref($close, 1)), {w})+1e-12)")
            names.append(f"SUMP{w}")
        if use("SUMN"):
            fields.append(f"Sum(Greater(Ref($close, 1)-$close, 0), {w})/(Sum(Abs($close-Ref($close, 1)), {w})+1e-12)")
            names.append(f"SUMN{w}")
        if use("SUMD"):
            fields.append(f"(Sum(Greater($close-Ref($close, 1), 0), {w})-Sum(Greater(Ref($close, 1)-$close, 0), {w}))/(Sum(Abs($close-Ref($close, 1)), {w})+1e-12)")
            names.append(f"SUMD{w}")
        if use("VMA"):
            fields.append(f"Mean($volume, {w})/($volume+1e-12)")
            names.append(f"VMA{w}")
        if use("VSTD"):
            fields.append(f"Std($volume, {w})/($volume+1e-12)")
            names.append(f"VSTD{w}")
        if use("WVMA"):
            fields.append(f"Std(Abs($close/Ref($close, 1)-1)*$volume, {w})/(Mean(Abs($close/Ref($close, 1)-1)*$volume, {w})+1e-12)")
            names.append(f"WVMA{w}")
        if use("VSUMP"):
            fields.append(f"Sum(Greater($volume-Ref($volume, 1), 0), {w})/(Sum(Abs($volume-Ref($volume, 1)), {w})+1e-12)")
            names.append(f"VSUMP{w}")
        if use("VSUMN"):
            fields.append(f"Sum(Greater(Ref($volume, 1)-$volume, 0), {w})/(Sum(Abs($volume-Ref($volume, 1)), {w})+1e-12)")
            names.append(f"VSUMN{w}")
        if use("VSUMD"):
            fields.append(f"(Sum(Greater($volume-Ref($volume, 1), 0), {w})-Sum(Greater(Ref($volume, 1)-$volume, 0), {w}))/(Sum(Abs($volume-Ref($volume, 1)), {w})+1e-12)")
            names.append(f"VSUMD{w}")
    
    return fields, names


if __name__ == "__main__":
    # 测试代码
    print("=" * 60)
    print("Alpha158因子库测试")
    print("=" * 60)
    
    # 创建默认配置
    config = Alpha158Config()
    alpha158 = Alpha158(config)
    
    # 打印因子信息
    factor_names = alpha158.get_factor_names()
    print(f"\n因子总数: {alpha158.get_factor_count()}")
    print(f"\n因子列表 (前20个):")
    for i, name in enumerate(factor_names[:20]):
        print(f"  {i+1}. {name}: {alpha158.get_factor_description(name)}")
    
    print(f"\n... 共 {len(factor_names)} 个因子")
