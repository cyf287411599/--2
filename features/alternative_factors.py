#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
另类因子整合模块
处理非传统数据（舆情情感、产业链景气度等）并转化为量化特征

因子分类：
1. 舆情情感因子: 新闻情感得分、社交媒体情感、研报情感等
2. 产业链因子: 上下游景气度、行业联动性、供应链关系等
3. 分析师因子: 分析师评级变化、盈利预测调整、目标价变化等
4. 机构行为因子: 机构持仓变化、北向资金流向、大宗交易等
5. 市场微观结构因子: 订单流不平衡、买卖价差、成交分布等
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
import warnings

warnings.filterwarnings('ignore')


@dataclass
class AlternativeFactorsConfig:
    """另类因子配置类"""
    
    # 舆情情感因子配置
    calculate_sentiment: bool = True
    sentiment_windows: List[int] = field(default_factory=lambda: [5, 10, 20, 60])
    
    # 产业链因子配置
    calculate_industry_chain: bool = True
    
    # 分析师因子配置
    calculate_analyst: bool = True
    
    # 机构行为因子配置
    calculate_institution: bool = True
    
    # 市场微观结构因子配置
    calculate_microstructure: bool = True
    
    # 数据频率配置
    freq: str = "daily"  # daily, weekly
    
    # 缺失值处理
    fillna_method: str = "ffill"


class AlternativeFactorCalculator:
    """
    另类因子计算器
    实现基于另类数据的因子计算逻辑
    """
    
    def __init__(self, config: Optional[AlternativeFactorsConfig] = None):
        """
        初始化另类因子计算器
        
        Args:
            config: 另类因子配置
        """
        self.config = config or AlternativeFactorsConfig()
    
    # ==================== 舆情情感因子 ====================
    
    def calc_sentiment_ma(self, sentiment: np.ndarray, window: int) -> np.ndarray:
        """
        情感得分移动平均
        公式: Mean(sentiment, window)
        含义: 过去window天的平均情感得分
        """
        s = pd.Series(sentiment)
        return s.rolling(window=window, min_periods=1).mean().values
    
    def calc_sentiment_momentum(self, sentiment: np.ndarray, window: int) -> np.ndarray:
        """
        情感动量
        公式: Mean(sentiment, window) - Mean(sentiment, 2*window)
        含义: 短期情感与长期情感的差值，反映情感变化趋势
        """
        s = pd.Series(sentiment)
        short_ma = s.rolling(window=window, min_periods=1).mean()
        long_ma = s.rolling(window=2*window, min_periods=1).mean()
        return (short_ma - long_ma).values
    
    def calc_sentiment_std(self, sentiment: np.ndarray, window: int) -> np.ndarray:
        """
        情感波动率
        公式: Std(sentiment, window)
        含义: 情感得分的波动程度，反映市场分歧
        """
        s = pd.Series(sentiment)
        return s.rolling(window=window, min_periods=1).std().values
    
    def calc_sentiment_skew(self, sentiment: np.ndarray, window: int) -> np.ndarray:
        """
        情感偏度
        公式: Skew(sentiment, window)
        含义: 情感分布的偏斜程度，反映极端情感的出现频率
        """
        s = pd.Series(sentiment)
        return s.rolling(window=window, min_periods=1).skew().values
    
    def calc_news_volume(self, news_count: np.ndarray, window: int) -> np.ndarray:
        """
        新闻热度
        公式: Sum(news_count, window)
        含义: 过去window天的新闻数量，反映市场关注度
        """
        s = pd.Series(news_count)
        return s.rolling(window=window, min_periods=1).sum().values
    
    def calc_sentiment_ratio(self, positive_count: np.ndarray, 
                            negative_count: np.ndarray, window: int) -> np.ndarray:
        """
        正负面情感比率
        公式: Sum(positive, window) / (Sum(positive, window) + Sum(negative, window))
        含义: 正面新闻占比
        """
        s_pos = pd.Series(positive_count)
        s_neg = pd.Series(negative_count)
        sum_pos = s_pos.rolling(window=window, min_periods=1).sum()
        sum_neg = s_neg.rolling(window=window, min_periods=1).sum()
        return (sum_pos / (sum_pos + sum_neg + 1e-12)).values
    
    # ==================== 产业链因子 ====================
    
    def calc_upstream_sentiment(self, upstream_sentiment: np.ndarray, 
                               weight: float = 0.5) -> np.ndarray:
        """
        上游行业情感
        公式: weighted_sentiment
        含义: 上游行业加权情感得分
        """
        return upstream_sentiment * weight
    
    def calc_downstream_sentiment(self, downstream_sentiment: np.ndarray, 
                                 weight: float = 0.5) -> np.ndarray:
        """
        下游行业情感
        公式: weighted_sentiment
        含义: 下游行业加权情感得分
        """
        return downstream_sentiment * weight
    
    def calc_industry_momentum_spread(self, stock_return: np.ndarray, 
                                      industry_return: np.ndarray, window: int) -> np.ndarray:
        """
        行业动量差
        公式: Mean(stock_return - industry_return, window)
        含义: 个股相对行业的超额收益动量
        """
        spread = stock_return - industry_return
        s = pd.Series(spread)
        return s.rolling(window=window, min_periods=1).mean().values
    
    def calc_supply_chain_pressure(self, inventory_change: np.ndarray, 
                                   demand_change: np.ndarray) -> np.ndarray:
        """
        供应链压力指数
        公式: (inventory_change - demand_change) / (|inventory_change| + |demand_change| + 1)
        含义: 库存变化与需求变化的差值，反映供需关系
        """
        return (inventory_change - demand_change) / (np.abs(inventory_change) + np.abs(demand_change) + 1)
    
    # ==================== 分析师因子 ====================
    
    def calc_rating_change(self, rating: np.ndarray, period: int = 1) -> np.ndarray:
        """
        评级变化
        公式: rating - Ref(rating, period)
        含义: 分析师评级的变化，正值表示评级上调
        """
        if len(rating) <= period:
            return np.zeros_like(rating)
        return rating - np.roll(rating, period)
    
    def calc_earnings_revision(self, eps_forecast: np.ndarray, period: int = 1) -> np.ndarray:
        """
        盈利预测调整
        公式: (eps_forecast - Ref(eps_forecast, period)) / Ref(eps_forecast, period)
        含义: 分析师盈利预测的变化率
        """
        if len(eps_forecast) <= period:
            return np.zeros_like(eps_forecast)
        eps_lag = np.roll(eps_forecast, period)
        return (eps_forecast - eps_lag) / (eps_lag + 1e-12)
    
    def calc_target_price_upside(self, target_price: np.ndarray, 
                                 current_price: np.ndarray) -> np.ndarray:
        """
        目标价上涨空间
        公式: (target_price - current_price) / current_price
        含义: 分析师目标价相对当前价格的上涨空间
        """
        return (target_price - current_price) / (current_price + 1e-12)
    
    def calc_analyst_coverage(self, analyst_count: np.ndarray, window: int = 90) -> np.ndarray:
        """
        分析师覆盖度
        公式: Mean(analyst_count, window)
        含义: 平均分析师覆盖数量，反映市场关注度
        """
        s = pd.Series(analyst_count)
        return s.rolling(window=window, min_periods=1).mean().values
    
    def calc_consensus_dispersion(self, eps_estimates: np.ndarray) -> np.ndarray:
        """
        分析师分歧度
        公式: Std(eps_estimates) / Mean(eps_estimates)
        含义: 分析师预测的离散程度，反映市场分歧
        """
        return np.std(eps_estimates) / (np.mean(eps_estimates) + 1e-12)
    
    # ==================== 机构行为因子 ====================
    
    def calc_institution_holding_change(self, holding_ratio: np.ndarray, 
                                        period: int = 1) -> np.ndarray:
        """
        机构持仓变化
        公式: holding_ratio - Ref(holding_ratio, period)
        含义: 机构持仓比例的变化
        """
        if len(holding_ratio) <= period:
            return np.zeros_like(holding_ratio)
        return holding_ratio - np.roll(holding_ratio, period)
    
    def calc_northbound_flow(self, northbound_buy: np.ndarray, 
                            northbound_sell: np.ndarray, window: int = 20) -> np.ndarray:
        """
        北向资金净流入
        公式: Sum(northbound_buy - northbound_sell, window)
        含义: 北向资金净买入金额
        """
        net_flow = northbound_buy - northbound_sell
        s = pd.Series(net_flow)
        return s.rolling(window=window, min_periods=1).sum().values
    
    def calc_block_trade_premium(self, block_price: np.ndarray, 
                                market_price: np.ndarray) -> np.ndarray:
        """
        大宗交易溢价率
        公式: (block_price - market_price) / market_price
        含义: 大宗交易价格相对市场价格的溢价
        """
        return (block_price - market_price) / (market_price + 1e-12)
    
    def calc_institution_concentration(self, top10_holding: np.ndarray, 
                                       total_holding: np.ndarray) -> np.ndarray:
        """
        机构集中度
        公式: top10_holding / total_holding
        含义: 前10大机构持仓占比
        """
        return top10_holding / (total_holding + 1e-12)
    
    # ==================== 市场微观结构因子 ====================
    
    def calc_order_imbalance(self, buy_volume: np.ndarray, 
                            sell_volume: np.ndarray) -> np.ndarray:
        """
        订单流不平衡
        公式: (buy_volume - sell_volume) / (buy_volume + sell_volume)
        含义: 买卖力量的不平衡程度
        """
        return (buy_volume - sell_volume) / (buy_volume + sell_volume + 1e-12)
    
    def calc_bid_ask_spread(self, bid_price: np.ndarray, 
                           ask_price: np.ndarray) -> np.ndarray:
        """
        买卖价差
        公式: (ask_price - bid_price) / ((ask_price + bid_price) / 2)
        含义: 流动性指标，价差越小流动性越好
        """
        return (ask_price - bid_price) / ((ask_price + bid_price) / 2 + 1e-12)
    
    def calc_volume_distribution(self, volume: np.ndarray, 
                                market_volume: np.ndarray, window: int = 20) -> np.ndarray:
        """
        成交量分布
        公式: Mean(volume / market_volume, window)
        含义: 个股成交量占市场成交量的平均比例
        """
        ratio = volume / (market_volume + 1e-12)
        s = pd.Series(ratio)
        return s.rolling(window=window, min_periods=1).mean().values
    
    def calc_price_impact(self, price_change: np.ndarray, 
                         volume: np.ndarray, window: int = 20) -> np.ndarray:
        """
        价格冲击
        公式: Abs(price_change) / volume
        含义: 单位成交量对价格的影响程度
        """
        impact = np.abs(price_change) / (volume + 1e-12)
        s = pd.Series(impact)
        return s.rolling(window=window, min_periods=1).mean().values
    
    def calc_amihud_illiquidity(self, return_abs: np.ndarray, 
                               volume: np.ndarray, window: int = 20) -> np.ndarray:
        """
        Amihud非流动性指标
        公式: Mean(|return| / volume, window)
        含义: 衡量流动性风险
        """
        illiq = return_abs / (volume + 1e-12)
        s = pd.Series(illiq)
        return s.rolling(window=window, min_periods=1).mean().values


class AlternativeFactors:
    """
    另类因子库类
    提供完整的另类因子计算接口
    """
    
    # 因子分类描述
    FACTOR_CATEGORIES = {
        "sentiment": "舆情情感因子 - 反映市场情绪和关注度",
        "industry_chain": "产业链因子 - 反映产业链上下游关系",
        "analyst": "分析师因子 - 反映分析师预期和行为",
        "institution": "机构行为因子 - 反映机构投资者行为",
        "microstructure": "市场微观结构因子 - 反映市场交易微观结构"
    }
    
    # 舆情情感因子列表
    SENTIMENT_FACTORS = [
        "SENTIMENT_MA", "SENTIMENT_MOMENTUM", "SENTIMENT_STD",
        "SENTIMENT_SKEW", "NEWS_VOLUME", "SENTIMENT_RATIO"
    ]
    
    # 产业链因子列表
    INDUSTRY_CHAIN_FACTORS = [
        "UPSTREAM_SENTIMENT", "DOWNSTREAM_SENTIMENT",
        "INDUSTRY_MOMENTUM_SPREAD", "SUPPLY_CHAIN_PRESSURE"
    ]
    
    # 分析师因子列表
    ANALYST_FACTORS = [
        "RATING_CHANGE", "EARNINGS_REVISION", "TARGET_PRICE_UPSIDE",
        "ANALYST_COVERAGE", "CONSENSUS_DISPERSION"
    ]
    
    # 机构行为因子列表
    INSTITUTION_FACTORS = [
        "INSTITUTION_HOLDING_CHANGE", "NORTHBOUND_FLOW",
        "BLOCK_TRADE_PREMIUM", "INSTITUTION_CONCENTRATION"
    ]
    
    # 市场微观结构因子列表
    MICROSTRUCTURE_FACTORS = [
        "ORDER_IMBALANCE", "BID_ASK_SPREAD", "VOLUME_DISTRIBUTION",
        "PRICE_IMPACT", "AMIHUD_ILLIQUIDITY"
    ]
    
    def __init__(self, config: Optional[AlternativeFactorsConfig] = None):
        """
        初始化另类因子库
        
        Args:
            config: 另类因子配置
        """
        self.config = config or AlternativeFactorsConfig()
        self.calculator = AlternativeFactorCalculator(self.config)
    
    def get_factor_names(self) -> List[str]:
        """
        获取所有因子名称列表
        
        Returns:
            因子名称列表
        """
        names = []
        
        # 舆情情感因子
        if self.config.calculate_sentiment:
            for factor in self.SENTIMENT_FACTORS:
                for window in self.config.sentiment_windows:
                    names.append(f"{factor}_{window}D")
        
        # 产业链因子
        if self.config.calculate_industry_chain:
            names.extend(self.INDUSTRY_CHAIN_FACTORS)
        
        # 分析师因子
        if self.config.calculate_analyst:
            names.extend(self.ANALYST_FACTORS)
        
        # 机构行为因子
        if self.config.calculate_institution:
            names.extend(self.INSTITUTION_FACTORS)
        
        # 市场微观结构因子
        if self.config.calculate_microstructure:
            names.extend(self.MICROSTRUCTURE_FACTORS)
        
        return names
    
    def get_factor_count(self) -> int:
        """
        获取因子总数
        
        Returns:
            因子数量
        """
        return len(self.get_factor_names())
    
    def calc_all_factors(self, alternative_data: pd.DataFrame) -> pd.DataFrame:
        """
        计算所有另类因子
        
        Args:
            alternative_data: 包含另类数据的DataFrame，必须包含以下列：
                舆情数据：
                - sentiment: 情感得分 (-1 到 1)
                - news_count: 新闻数量
                - positive_count: 正面新闻数量
                - negative_count: 负面新闻数量
                
                产业链数据：
                - upstream_sentiment: 上游行业情感
                - downstream_sentiment: 下游行业情感
                - stock_return: 股票收益率
                - industry_return: 行业收益率
                - inventory_change: 库存变化
                - demand_change: 需求变化
                
                分析师数据：
                - rating: 分析师评级 (1-5)
                - eps_forecast: EPS预测
                - target_price: 目标价
                - current_price: 当前价格
                - analyst_count: 分析师数量
                - eps_estimates: EPS预测列表
                
                机构行为数据：
                - holding_ratio: 机构持仓比例
                - northbound_buy: 北向买入金额
                - northbound_sell: 北向卖出金额
                - block_price: 大宗交易价格
                - market_price: 市场价格
                - top10_holding: 前10大机构持仓
                - total_holding: 总机构持仓
                
                微观结构数据：
                - buy_volume: 买入量
                - sell_volume: 卖出量
                - bid_price: 买一价
                - ask_price: 卖一价
                - volume: 成交量
                - market_volume: 市场成交量
                - price_change: 价格变化
                - return_abs: 收益率绝对值
        
        Returns:
            包含所有另类因子的DataFrame
        """
        # 结果字典
        factors = {}
        
        # 1. 舆情情感因子
        if self.config.calculate_sentiment:
            for window in self.config.sentiment_windows:
                if 'sentiment' in alternative_data.columns:
                    factors[f'SENTIMENT_MA_{window}D'] = self.calculator.calc_sentiment_ma(
                        alternative_data['sentiment'].values, window
                    )
                    factors[f'SENTIMENT_MOMENTUM_{window}D'] = self.calculator.calc_sentiment_momentum(
                        alternative_data['sentiment'].values, window
                    )
                    factors[f'SENTIMENT_STD_{window}D'] = self.calculator.calc_sentiment_std(
                        alternative_data['sentiment'].values, window
                    )
                    factors[f'SENTIMENT_SKEW_{window}D'] = self.calculator.calc_sentiment_skew(
                        alternative_data['sentiment'].values, window
                    )
                
                if 'news_count' in alternative_data.columns:
                    factors[f'NEWS_VOLUME_{window}D'] = self.calculator.calc_news_volume(
                        alternative_data['news_count'].values, window
                    )
                
                if 'positive_count' in alternative_data.columns and 'negative_count' in alternative_data.columns:
                    factors[f'SENTIMENT_RATIO_{window}D'] = self.calculator.calc_sentiment_ratio(
                        alternative_data['positive_count'].values,
                        alternative_data['negative_count'].values,
                        window
                    )
        
        # 2. 产业链因子
        if self.config.calculate_industry_chain:
            if 'upstream_sentiment' in alternative_data.columns:
                factors['UPSTREAM_SENTIMENT'] = self.calculator.calc_upstream_sentiment(
                    alternative_data['upstream_sentiment'].values
                )
            
            if 'downstream_sentiment' in alternative_data.columns:
                factors['DOWNSTREAM_SENTIMENT'] = self.calculator.calc_downstream_sentiment(
                    alternative_data['downstream_sentiment'].values
                )
            
            if 'stock_return' in alternative_data.columns and 'industry_return' in alternative_data.columns:
                factors['INDUSTRY_MOMENTUM_SPREAD'] = self.calculator.calc_industry_momentum_spread(
                    alternative_data['stock_return'].values,
                    alternative_data['industry_return'].values,
                    window=20
                )
            
            if 'inventory_change' in alternative_data.columns and 'demand_change' in alternative_data.columns:
                factors['SUPPLY_CHAIN_PRESSURE'] = self.calculator.calc_supply_chain_pressure(
                    alternative_data['inventory_change'].values,
                    alternative_data['demand_change'].values
                )
        
        # 3. 分析师因子
        if self.config.calculate_analyst:
            if 'rating' in alternative_data.columns:
                factors['RATING_CHANGE'] = self.calculator.calc_rating_change(
                    alternative_data['rating'].values
                )
            
            if 'eps_forecast' in alternative_data.columns:
                factors['EARNINGS_REVISION'] = self.calculator.calc_earnings_revision(
                    alternative_data['eps_forecast'].values
                )
            
            if 'target_price' in alternative_data.columns and 'current_price' in alternative_data.columns:
                factors['TARGET_PRICE_UPSIDE'] = self.calculator.calc_target_price_upside(
                    alternative_data['target_price'].values,
                    alternative_data['current_price'].values
                )
            
            if 'analyst_count' in alternative_data.columns:
                factors['ANALYST_COVERAGE'] = self.calculator.calc_analyst_coverage(
                    alternative_data['analyst_count'].values
                )
            
            if 'eps_estimates' in alternative_data.columns:
                factors['CONSENSUS_DISPERSION'] = self.calculator.calc_consensus_dispersion(
                    alternative_data['eps_estimates'].values
                )
        
        # 4. 机构行为因子
        if self.config.calculate_institution:
            if 'holding_ratio' in alternative_data.columns:
                factors['INSTITUTION_HOLDING_CHANGE'] = self.calculator.calc_institution_holding_change(
                    alternative_data['holding_ratio'].values
                )
            
            if 'northbound_buy' in alternative_data.columns and 'northbound_sell' in alternative_data.columns:
                factors['NORTHBOUND_FLOW'] = self.calculator.calc_northbound_flow(
                    alternative_data['northbound_buy'].values,
                    alternative_data['northbound_sell'].values
                )
            
            if 'block_price' in alternative_data.columns and 'market_price' in alternative_data.columns:
                factors['BLOCK_TRADE_PREMIUM'] = self.calculator.calc_block_trade_premium(
                    alternative_data['block_price'].values,
                    alternative_data['market_price'].values
                )
            
            if 'top10_holding' in alternative_data.columns and 'total_holding' in alternative_data.columns:
                factors['INSTITUTION_CONCENTRATION'] = self.calculator.calc_institution_concentration(
                    alternative_data['top10_holding'].values,
                    alternative_data['total_holding'].values
                )
        
        # 5. 市场微观结构因子
        if self.config.calculate_microstructure:
            if 'buy_volume' in alternative_data.columns and 'sell_volume' in alternative_data.columns:
                factors['ORDER_IMBALANCE'] = self.calculator.calc_order_imbalance(
                    alternative_data['buy_volume'].values,
                    alternative_data['sell_volume'].values
                )
            
            if 'bid_price' in alternative_data.columns and 'ask_price' in alternative_data.columns:
                factors['BID_ASK_SPREAD'] = self.calculator.calc_bid_ask_spread(
                    alternative_data['bid_price'].values,
                    alternative_data['ask_price'].values
                )
            
            if 'volume' in alternative_data.columns and 'market_volume' in alternative_data.columns:
                factors['VOLUME_DISTRIBUTION'] = self.calculator.calc_volume_distribution(
                    alternative_data['volume'].values,
                    alternative_data['market_volume'].values
                )
            
            if 'price_change' in alternative_data.columns and 'volume' in alternative_data.columns:
                factors['PRICE_IMPACT'] = self.calculator.calc_price_impact(
                    alternative_data['price_change'].values,
                    alternative_data['volume'].values
                )
            
            if 'return_abs' in alternative_data.columns and 'volume' in alternative_data.columns:
                factors['AMIHUD_ILLIQUIDITY'] = self.calculator.calc_amihud_illiquidity(
                    alternative_data['return_abs'].values,
                    alternative_data['volume'].values
                )
        
        # 构建结果DataFrame
        result_df = pd.DataFrame(factors, index=alternative_data.index)
        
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
            # 舆情情感因子
            "SENTIMENT_MA": "情感得分移动平均 - 过去N天平均情感得分",
            "SENTIMENT_MOMENTUM": "情感动量 - 短期与长期情感差值",
            "SENTIMENT_STD": "情感波动率 - 情感得分的波动程度",
            "SENTIMENT_SKEW": "情感偏度 - 情感分布的偏斜程度",
            "NEWS_VOLUME": "新闻热度 - 新闻数量",
            "SENTIMENT_RATIO": "正负面情感比率 - 正面新闻占比",
            
            # 产业链因子
            "UPSTREAM_SENTIMENT": "上游行业情感 - 上游行业加权情感得分",
            "DOWNSTREAM_SENTIMENT": "下游行业情感 - 下游行业加权情感得分",
            "INDUSTRY_MOMENTUM_SPREAD": "行业动量差 - 个股相对行业超额收益动量",
            "SUPPLY_CHAIN_PRESSURE": "供应链压力指数 - 库存与需求变化差值",
            
            # 分析师因子
            "RATING_CHANGE": "评级变化 - 分析师评级变化",
            "EARNINGS_REVISION": "盈利预测调整 - 分析师盈利预测变化率",
            "TARGET_PRICE_UPSIDE": "目标价上涨空间 - 目标价相对当前价格空间",
            "ANALYST_COVERAGE": "分析师覆盖度 - 平均分析师覆盖数量",
            "CONSENSUS_DISPERSION": "分析师分歧度 - 分析师预测离散程度",
            
            # 机构行为因子
            "INSTITUTION_HOLDING_CHANGE": "机构持仓变化 - 机构持仓比例变化",
            "NORTHBOUND_FLOW": "北向资金净流入 - 北向资金净买入金额",
            "BLOCK_TRADE_PREMIUM": "大宗交易溢价率 - 大宗交易价格溢价",
            "INSTITUTION_CONCENTRATION": "机构集中度 - 前10大机构持仓占比",
            
            # 市场微观结构因子
            "ORDER_IMBALANCE": "订单流不平衡 - 买卖力量不平衡程度",
            "BID_ASK_SPREAD": "买卖价差 - 流动性指标",
            "VOLUME_DISTRIBUTION": "成交量分布 - 个股成交量占市场比例",
            "PRICE_IMPACT": "价格冲击 - 单位成交量对价格影响",
            "AMIHUD_ILLIQUIDITY": "Amihud非流动性 - 流动性风险指标"
        }
        
        # 处理带窗口后缀的因子名
        base_name = factor_name.split('_')[0]
        for key in descriptions:
            if factor_name.startswith(key):
                return descriptions[key]
        return descriptions.get(base_name, f"未知因子: {factor_name}")


def generate_sample_alternative_data(n_days: int = 250) -> pd.DataFrame:
    """
    生成样本另类数据用于测试
    
    Args:
        n_days: 数据天数
        
    Returns:
        包含另类数据的DataFrame
    """
    np.random.seed(42)
    
    # 生成日期
    dates = pd.date_range(start='2020-01-01', periods=n_days, freq='B')
    
    # 舆情数据
    sentiment = np.random.randn(n_days) * 0.3  # 情感得分
    sentiment = np.clip(sentiment, -1, 1)
    news_count = np.random.randint(0, 50, n_days)
    positive_count = (news_count * (0.5 + sentiment * 0.3)).astype(int)
    negative_count = news_count - positive_count
    
    # 产业链数据
    upstream_sentiment = np.random.randn(n_days) * 0.2
    downstream_sentiment = np.random.randn(n_days) * 0.2
    stock_return = np.random.randn(n_days) * 0.02
    industry_return = np.random.randn(n_days) * 0.015
    inventory_change = np.random.randn(n_days) * 0.05
    demand_change = np.random.randn(n_days) * 0.05
    
    # 分析师数据
    rating = np.random.randint(1, 6, n_days).astype(float)
    eps_forecast = 1.0 + np.cumsum(np.random.randn(n_days) * 0.05)
    current_price = 20 + np.cumsum(np.random.randn(n_days) * 0.5)
    target_price = current_price * (1.1 + np.random.randn(n_days) * 0.1)
    analyst_count = np.random.randint(3, 20, n_days)
    eps_estimates = np.random.randn(n_days) * 0.1 + 1.0
    
    # 机构行为数据
    holding_ratio = np.random.uniform(0.1, 0.6, n_days)
    northbound_buy = np.random.uniform(0, 1e8, n_days)
    northbound_sell = np.random.uniform(0, 1e8, n_days)
    block_price = current_price * (0.95 + np.random.randn(n_days) * 0.05)
    market_price = current_price
    top10_holding = holding_ratio * (0.4 + np.random.randn(n_days) * 0.1)
    total_holding = holding_ratio
    
    # 微观结构数据
    buy_volume = np.random.uniform(1e6, 1e7, n_days)
    sell_volume = np.random.uniform(1e6, 1e7, n_days)
    bid_price = current_price * (1 - np.random.uniform(0.001, 0.01, n_days))
    ask_price = current_price * (1 + np.random.uniform(0.001, 0.01, n_days))
    volume = buy_volume + sell_volume
    market_volume = volume * 100
    price_change = np.diff(current_price, prepend=current_price[0])
    return_abs = np.abs(stock_return)
    
    # 创建DataFrame
    data = {
        'sentiment': sentiment,
        'news_count': news_count,
        'positive_count': positive_count,
        'negative_count': negative_count,
        'upstream_sentiment': upstream_sentiment,
        'downstream_sentiment': downstream_sentiment,
        'stock_return': stock_return,
        'industry_return': industry_return,
        'inventory_change': inventory_change,
        'demand_change': demand_change,
        'rating': rating,
        'eps_forecast': eps_forecast,
        'current_price': current_price,
        'target_price': target_price,
        'analyst_count': analyst_count,
        'eps_estimates': eps_estimates,
        'holding_ratio': holding_ratio,
        'northbound_buy': northbound_buy,
        'northbound_sell': northbound_sell,
        'block_price': block_price,
        'market_price': market_price,
        'top10_holding': top10_holding,
        'total_holding': total_holding,
        'buy_volume': buy_volume,
        'sell_volume': sell_volume,
        'bid_price': bid_price,
        'ask_price': ask_price,
        'volume': volume,
        'market_volume': market_volume,
        'price_change': price_change,
        'return_abs': return_abs
    }
    
    df = pd.DataFrame(data, index=dates)
    return df


if __name__ == "__main__":
    """测试代码"""
    print("=" * 60)
    print("另类因子整合模块测试")
    print("=" * 60)
    
    # 生成测试数据
    alternative_data = generate_sample_alternative_data(250)
    print(f"生成测试数据: {len(alternative_data)} 天")
    print(f"数据日期范围: {alternative_data.index[0]} 到 {alternative_data.index[-1]}")
    
    # 创建另类因子实例
    config = AlternativeFactorsConfig()
    alternative_factors = AlternativeFactors(config)
    
    # 获取因子信息
    factor_names = alternative_factors.get_factor_names()
    factor_count = alternative_factors.get_factor_count()
    
    print(f"\n因子库信息:")
    print("-" * 50)
    print(f"因子总数: {factor_count}")
    print(f"因子列表 (前30个):")
    for i, name in enumerate(factor_names[:30]):
        print(f"  {i+1}. {name}: {alternative_factors.get_factor_description(name)}")
    
    # 计算所有因子
    print(f"\n计算所有另类因子...")
    factors_df = alternative_factors.calc_all_factors(alternative_data)
    
    print(f"计算完成! 结果形状: {factors_df.shape}")
    print(f"因子数量: {len(factors_df.columns)}")
    
    # 显示因子统计信息
    print(f"\n因子统计信息 (前10个因子):")
    print("-" * 50)
    stats_df = factors_df.describe().T
    stats_df = stats_df[["count", "mean", "std", "min", "max"]]
    print(stats_df.head(10).to_string())
    
    # 检查缺失值
    print(f"\n缺失值检查:")
    print("-" * 50)
    nan_counts = factors_df.isna().sum()
    total_nans = nan_counts.sum()
    print(f"总缺失值数量: {total_nans}")
    if total_nans > 0:
        print(f"有缺失值的因子:")
        for col in nan_counts[nan_counts > 0].index:
            print(f"  {col}: {nan_counts[col]}")
    
    print("\n测试完成!")
