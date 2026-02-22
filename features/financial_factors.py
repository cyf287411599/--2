#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
财务因子挖掘模块
从财务报表中提取因子，包括盈利质量、成长和估值因子

因子分类：
1. 盈利质量因子: ROIC、ROE 加速、净利润现金含量等
2. 成长因子: 营收增速、净利润增速、扣非净利润增速等
3. 估值因子: PB、PE、PS、PEG 等
4. 运营效率因子: 资产周转率、存货周转率、应收账款周转率等
5. 财务健康因子: 资产负债率、流动比率、速动比率等
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
import warnings

warnings.filterwarnings('ignore')


@dataclass
class FinancialFactorsConfig:
    """财务因子配置类"""
    
    # 盈利质量因子配置
    calculate_profit_quality: bool = True
    
    # 成长因子配置
    calculate_growth: bool = True
    growth_periods: List[int] = field(default_factory=lambda: [1, 3, 5])  # 同比、3年复合、5年复合
    
    # 估值因子配置
    calculate_valuation: bool = True
    industry_adjusted: bool = False  # 是否行业调整
    
    # 运营效率因子配置
    calculate_operation: bool = True
    
    # 财务健康因子配置
    calculate_financial_health: bool = True
    
    # 数据频率配置
    freq: str = "quarter"  # quarter, annual
    
    # 缺失值处理
    fillna_method: str = "ffill"  # ffill, mean, median


class FinancialFactorCalculator:
    """
    财务因子计算器
    实现基于财务报表数据的因子计算逻辑
    """
    
    def __init__(self, config: Optional[FinancialFactorsConfig] = None):
        """
        初始化财务因子计算器
        
        Args:
            config: 财务因子配置
        """
        self.config = config or FinancialFactorsConfig()
    
    # ==================== 盈利质量因子 ====================
    
    def calc_roic(self, ebit: np.ndarray, total_assets: np.ndarray, 
                  current_liabilities: np.ndarray) -> np.ndarray:
        """
        ROIC: 投入资本回报率
        公式: EBIT / (总资 - 流动负债)
        含义: 衡量公司运用投入资本创造利润的能力
        """
        invested_capital = total_assets - current_liabilities
        return ebit / (invested_capital + 1e-12)
    
    def calc_roe(self, net_profit: np.ndarray, equity: np.ndarray) -> np.ndarray:
        """
        ROE: 净资产收益率
        公式: 净利润 / 股东权益
        含义: 衡量公司运用股东资本的效率
        """
        return net_profit / (equity + 1e-12)
    
    def calc_roe_growth(self, roe: np.ndarray, period: int = 1) -> np.ndarray:
        """
        ROE 加速
        公式: (当期ROE - 上期ROE) / 上期ROE
        含义: ROE的变化率，反映盈利能力的变化趋势
        """
        if len(roe) <= period:
            return np.zeros_like(roe)
        roe_lag = np.roll(roe, period)
        return (roe - roe_lag) / (roe_lag + 1e-12)
    
    def calc_profit_cash_ratio(self, net_profit: np.ndarray, 
                              operating_cash_flow: np.ndarray) -> np.ndarray:
        """
        净利润现金含量
        公式: 经营活动现金流量 / 净利润
        含义: 衡量净利润的现金实现程度
        """
        return operating_cash_flow / (net_profit + 1e-12)
    
    def calc_gross_margin(self, revenue: np.ndarray, cost_of_sales: np.ndarray) -> np.ndarray:
        """
        毛利率
        公式: (营业收入 - 营业成本) / 营业收入
        含义: 衡量公司产品的盈利能力
        """
        return (revenue - cost_of_sales) / (revenue + 1e-12)
    
    def calc_operating_margin(self, operating_profit: np.ndarray, 
                             revenue: np.ndarray) -> np.ndarray:
        """
        营业利润率
        公式: 营业利润 / 营业收入
        含义: 衡量公司经营活动的盈利能力
        """
        return operating_profit / (revenue + 1e-12)
    
    # ==================== 成长因子 ====================
    
    def calc_growth_rate(self, data: np.ndarray, period: int = 1) -> np.ndarray:
        """
        计算同比增长率
        公式: (当期值 - 同期值) / 同期值
        
        Args:
            data: 时间序列数据
            period: 周期数
            
        Returns:
            增长率序列
        """
        if len(data) <= period:
            return np.zeros_like(data)
        data_lag = np.roll(data, period)
        return (data - data_lag) / (data_lag + 1e-12)
    
    def calc_compound_growth_rate(self, data: np.ndarray, period: int = 3) -> np.ndarray:
        """
        计算复合增长率
        公式: (当期值 / 基期值)^(1/period) - 1
        
        Args:
            data: 时间序列数据
            period: 年数
            
        Returns:
            复合增长率序列
        """
        if len(data) <= period:
            return np.zeros_like(data)
        data_lag = np.roll(data, period)
        return (data / (data_lag + 1e-12)) ** (1 / period) - 1
    
    def calc_revenue_growth(self, revenue: np.ndarray, period: int = 1) -> np.ndarray:
        """
        营收增长率
        """
        return self.calc_growth_rate(revenue, period)
    
    def calc_net_profit_growth(self, net_profit: np.ndarray, period: int = 1) -> np.ndarray:
        """
        净利润增长率
        """
        return self.calc_growth_rate(net_profit, period)
    
    def calc_non_gaap_profit_growth(self, non_gaap_profit: np.ndarray, 
                                   period: int = 1) -> np.ndarray:
        """
        扣非净利润增长率
        """
        return self.calc_growth_rate(non_gaap_profit, period)
    
    def calc_ebitda_growth(self, ebitda: np.ndarray, period: int = 1) -> np.ndarray:
        """
        EBITDA增长率
        """
        return self.calc_growth_rate(ebitda, period)
    
    # ==================== 估值因子 ====================
    
    def calc_pe(self, market_cap: np.ndarray, net_profit: np.ndarray) -> np.ndarray:
        """
        PE: 市盈率
        公式: 市值 / 净利润
        """
        return market_cap / (net_profit + 1e-12)
    
    def calc_pb(self, market_cap: np.ndarray, equity: np.ndarray) -> np.ndarray:
        """
        PB: 市净率
        公式: 市值 / 股东权益
        """
        return market_cap / (equity + 1e-12)
    
    def calc_ps(self, market_cap: np.ndarray, revenue: np.ndarray) -> np.ndarray:
        """
        PS: 市销率
        公式: 市值 / 营业收入
        """
        return market_cap / (revenue + 1e-12)
    
    def calc_ev_ebitda(self, enterprise_value: np.ndarray, ebitda: np.ndarray) -> np.ndarray:
        """
        EV/EBITDA: 企业价值与EBITDA比率
        公式: 企业价值 / EBITDA
        """
        return enterprise_value / (ebitda + 1e-12)
    
    def calc_peg(self, pe: np.ndarray, growth_rate: np.ndarray) -> np.ndarray:
        """
        PEG: 市盈率相对盈利增长比率
        公式: PE / (净利润增长率 * 100)
        """
        return pe / (growth_rate * 100 + 1e-12)
    
    # ==================== 运营效率因子 ====================
    
    def calc_asset_turnover(self, revenue: np.ndarray, total_assets: np.ndarray) -> np.ndarray:
        """
        资产周转率
        公式: 营业收入 / 平均总资产
        """
        return revenue / (total_assets + 1e-12)
    
    def calc_inventory_turnover(self, cost_of_sales: np.ndarray, 
                               inventory: np.ndarray) -> np.ndarray:
        """
        存货周转率
        公式: 营业成本 / 平均存货
        """
        return cost_of_sales / (inventory + 1e-12)
    
    def calc_receivables_turnover(self, revenue: np.ndarray, 
                                 receivables: np.ndarray) -> np.ndarray:
        """
        应收账款周转率
        公式: 营业收入 / 平均应收账款
        """
        return revenue / (receivables + 1e-12)
    
    def calc_operating_cycle(self, inventory_turnover: np.ndarray, 
                            receivables_turnover: np.ndarray) -> np.ndarray:
        """
        营业周期
        公式: 365 / 存货周转率 + 365 / 应收账款周转率
        """
        return 365 / (inventory_turnover + 1e-12) + 365 / (receivables_turnover + 1e-12)
    
    # ==================== 财务健康因子 ====================
    
    def calc_debt_to_assets(self, total_liabilities: np.ndarray, 
                           total_assets: np.ndarray) -> np.ndarray:
        """
        资产负债率
        公式: 总负债 / 总资产
        """
        return total_liabilities / (total_assets + 1e-12)
    
    def calc_current_ratio(self, current_assets: np.ndarray, 
                          current_liabilities: np.ndarray) -> np.ndarray:
        """
        流动比率
        公式: 流动资产 / 流动负债
        """
        return current_assets / (current_liabilities + 1e-12)
    
    def calc_quick_ratio(self, current_assets: np.ndarray, inventory: np.ndarray, 
                        current_liabilities: np.ndarray) -> np.ndarray:
        """
        速动比率
        公式: (流动资产 - 存货) / 流动负债
        """
        return (current_assets - inventory) / (current_liabilities + 1e-12)
    
    def calc_interest_coverage(self, ebit: np.ndarray, interest_expense: np.ndarray) -> np.ndarray:
        """
        利息保障倍数
        公式: EBIT / 利息费用
        """
        return ebit / (interest_expense + 1e-12)
    
    def calc_cash_flow_to_debt(self, operating_cash_flow: np.ndarray, 
                              total_liabilities: np.ndarray) -> np.ndarray:
        """
        现金流对负债比率
        公式: 经营活动现金流量 / 总负债
        """
        return operating_cash_flow / (total_liabilities + 1e-12)


class FinancialFactors:
    """
    财务因子库类
    提供完整的财务因子计算接口
    """
    
    # 因子分类描述
    FACTOR_CATEGORIES = {
        "profit_quality": "盈利质量因子 - 反映公司盈利能力和质量",
        "growth": "成长因子 - 反映公司增长速度和趋势",
        "valuation": "估值因子 - 反映公司估值水平",
        "operation": "运营效率因子 - 反映公司运营管理效率",
        "financial_health": "财务健康因子 - 反映公司财务状况健康程度"
    }
    
    # 盈利质量因子列表
    PROFIT_QUALITY_FACTORS = [
        "ROIC", "ROE", "ROE_GROWTH", "PROFIT_CASH_RATIO",
        "GROSS_MARGIN", "OPERATING_MARGIN"
    ]
    
    # 成长因子列表
    GROWTH_FACTORS = [
        "REVENUE_GROWTH", "NET_PROFIT_GROWTH", 
        "NON_GAAP_PROFIT_GROWTH", "EBITDA_GROWTH"
    ]
    
    # 估值因子列表
    VALUATION_FACTORS = [
        "PE", "PB", "PS", "EV_EBITDA", "PEG"
    ]
    
    # 运营效率因子列表
    OPERATION_FACTORS = [
        "ASSET_TURNOVER", "INVENTORY_TURNOVER", 
        "RECEIVABLES_TURNOVER", "OPERATING_CYCLE"
    ]
    
    # 财务健康因子列表
    FINANCIAL_HEALTH_FACTORS = [
        "DEBT_TO_ASSETS", "CURRENT_RATIO", "QUICK_RATIO", 
        "INTEREST_COVERAGE", "CASH_FLOW_TO_DEBT"
    ]
    
    def __init__(self, config: Optional[FinancialFactorsConfig] = None):
        """
        初始化财务因子库
        
        Args:
            config: 财务因子配置
        """
        self.config = config or FinancialFactorsConfig()
        self.calculator = FinancialFactorCalculator(self.config)
    
    def get_factor_names(self) -> List[str]:
        """
        获取所有因子名称列表
        
        Returns:
            因子名称列表
        """
        names = []
        
        # 盈利质量因子
        if self.config.calculate_profit_quality:
            names.extend(self.PROFIT_QUALITY_FACTORS)
        
        # 成长因子
        if self.config.calculate_growth:
            for factor in self.GROWTH_FACTORS:
                for period in self.config.growth_periods:
                    names.append(f"{factor}_{period}Y")
        
        # 估值因子
        if self.config.calculate_valuation:
            names.extend(self.VALUATION_FACTORS)
            if self.config.industry_adjusted:
                names.extend([f"{f}_IND_ADJ" for f in self.VALUATION_FACTORS])
        
        # 运营效率因子
        if self.config.calculate_operation:
            names.extend(self.OPERATION_FACTORS)
        
        # 财务健康因子
        if self.config.calculate_financial_health:
            names.extend(self.FINANCIAL_HEALTH_FACTORS)
        
        return names
    
    def get_factor_count(self) -> int:
        """
        获取因子总数
        
        Returns:
            因子数量
        """
        return len(self.get_factor_names())
    
    def calc_all_factors(self, financial_data: pd.DataFrame) -> pd.DataFrame:
        """
        计算所有财务因子
        
        Args:
            financial_data: 包含财务报表数据的DataFrame，必须包含以下列：
                基本财务数据：
                - revenue: 营业收入
                - cost_of_sales: 营业成本
                - gross_profit: 毛利润
                - operating_profit: 营业利润
                - ebit: 息税前利润
                - ebitda: 息税折旧摊销前利润
                - net_profit: 净利润
                - non_gaap_profit: 扣非净利润
                - operating_cash_flow: 经营活动现金流量
                
                资产负债表数据：
                - total_assets: 总资产
                - current_assets: 流动资产
                - inventory: 存货
                - receivables: 应收账款
                - total_liabilities: 总负债
                - current_liabilities: 流动负债
                - equity: 股东权益
                
                估值数据：
                - market_cap: 市值
                - enterprise_value: 企业价值
                
                其他数据：
                - interest_expense: 利息费用
        
        Returns:
            包含所有财务因子的DataFrame
        """
        # 结果字典
        factors = {}
        
        # 1. 盈利质量因子
        if self.config.calculate_profit_quality:
            if 'ebit' in financial_data.columns and 'total_assets' in financial_data.columns and 'current_liabilities' in financial_data.columns:
                factors['ROIC'] = self.calculator.calc_roic(
                    financial_data['ebit'].values,
                    financial_data['total_assets'].values,
                    financial_data['current_liabilities'].values
                )
            
            if 'net_profit' in financial_data.columns and 'equity' in financial_data.columns:
                factors['ROE'] = self.calculator.calc_roe(
                    financial_data['net_profit'].values,
                    financial_data['equity'].values
                )
                # 计算ROE增长率
                factors['ROE_GROWTH'] = self.calculator.calc_roe_growth(factors['ROE'])
            
            if 'net_profit' in financial_data.columns and 'operating_cash_flow' in financial_data.columns:
                factors['PROFIT_CASH_RATIO'] = self.calculator.calc_profit_cash_ratio(
                    financial_data['net_profit'].values,
                    financial_data['operating_cash_flow'].values
                )
            
            if 'revenue' in financial_data.columns and 'cost_of_sales' in financial_data.columns:
                factors['GROSS_MARGIN'] = self.calculator.calc_gross_margin(
                    financial_data['revenue'].values,
                    financial_data['cost_of_sales'].values
                )
            
            if 'operating_profit' in financial_data.columns and 'revenue' in financial_data.columns:
                factors['OPERATING_MARGIN'] = self.calculator.calc_operating_margin(
                    financial_data['operating_profit'].values,
                    financial_data['revenue'].values
                )
        
        # 2. 成长因子
        if self.config.calculate_growth:
            for period in self.config.growth_periods:
                if 'revenue' in financial_data.columns:
                    factors[f'REVENUE_GROWTH_{period}Y'] = self.calculator.calc_revenue_growth(
                        financial_data['revenue'].values, period
                    )
                
                if 'net_profit' in financial_data.columns:
                    factors[f'NET_PROFIT_GROWTH_{period}Y'] = self.calculator.calc_net_profit_growth(
                        financial_data['net_profit'].values, period
                    )
                
                if 'non_gaap_profit' in financial_data.columns:
                    factors[f'NON_GAAP_PROFIT_GROWTH_{period}Y'] = self.calculator.calc_non_gaap_profit_growth(
                        financial_data['non_gaap_profit'].values, period
                    )
                
                if 'ebitda' in financial_data.columns:
                    factors[f'EBITDA_GROWTH_{period}Y'] = self.calculator.calc_ebitda_growth(
                        financial_data['ebitda'].values, period
                    )
        
        # 3. 估值因子
        if self.config.calculate_valuation:
            if 'market_cap' in financial_data.columns and 'net_profit' in financial_data.columns:
                factors['PE'] = self.calculator.calc_pe(
                    financial_data['market_cap'].values,
                    financial_data['net_profit'].values
                )
            
            if 'market_cap' in financial_data.columns and 'equity' in financial_data.columns:
                factors['PB'] = self.calculator.calc_pb(
                    financial_data['market_cap'].values,
                    financial_data['equity'].values
                )
            
            if 'market_cap' in financial_data.columns and 'revenue' in financial_data.columns:
                factors['PS'] = self.calculator.calc_ps(
                    financial_data['market_cap'].values,
                    financial_data['revenue'].values
                )
            
            if 'enterprise_value' in financial_data.columns and 'ebitda' in financial_data.columns:
                factors['EV_EBITDA'] = self.calculator.calc_ev_ebitda(
                    financial_data['enterprise_value'].values,
                    financial_data['ebitda'].values
                )
            
            if 'PE' in factors and 'net_profit' in financial_data.columns:
                # 计算PEG比率
                growth_rate = self.calculator.calc_growth_rate(financial_data['net_profit'].values)
                factors['PEG'] = self.calculator.calc_peg(factors['PE'], growth_rate)
        
        # 4. 运营效率因子
        if self.config.calculate_operation:
            if 'revenue' in financial_data.columns and 'total_assets' in financial_data.columns:
                factors['ASSET_TURNOVER'] = self.calculator.calc_asset_turnover(
                    financial_data['revenue'].values,
                    financial_data['total_assets'].values
                )
            
            if 'cost_of_sales' in financial_data.columns and 'inventory' in financial_data.columns:
                factors['INVENTORY_TURNOVER'] = self.calculator.calc_inventory_turnover(
                    financial_data['cost_of_sales'].values,
                    financial_data['inventory'].values
                )
            
            if 'revenue' in financial_data.columns and 'receivables' in financial_data.columns:
                factors['RECEIVABLES_TURNOVER'] = self.calculator.calc_receivables_turnover(
                    financial_data['revenue'].values,
                    financial_data['receivables'].values
                )
            
            if 'INVENTORY_TURNOVER' in factors and 'RECEIVABLES_TURNOVER' in factors:
                factors['OPERATING_CYCLE'] = self.calculator.calc_operating_cycle(
                    factors['INVENTORY_TURNOVER'],
                    factors['RECEIVABLES_TURNOVER']
                )
        
        # 5. 财务健康因子
        if self.config.calculate_financial_health:
            if 'total_liabilities' in financial_data.columns and 'total_assets' in financial_data.columns:
                factors['DEBT_TO_ASSETS'] = self.calculator.calc_debt_to_assets(
                    financial_data['total_liabilities'].values,
                    financial_data['total_assets'].values
                )
            
            if 'current_assets' in financial_data.columns and 'current_liabilities' in financial_data.columns:
                factors['CURRENT_RATIO'] = self.calculator.calc_current_ratio(
                    financial_data['current_assets'].values,
                    financial_data['current_liabilities'].values
                )
            
            if 'current_assets' in financial_data.columns and 'inventory' in financial_data.columns and 'current_liabilities' in financial_data.columns:
                factors['QUICK_RATIO'] = self.calculator.calc_quick_ratio(
                    financial_data['current_assets'].values,
                    financial_data['inventory'].values,
                    financial_data['current_liabilities'].values
                )
            
            if 'ebit' in financial_data.columns and 'interest_expense' in financial_data.columns:
                factors['INTEREST_COVERAGE'] = self.calculator.calc_interest_coverage(
                    financial_data['ebit'].values,
                    financial_data['interest_expense'].values
                )
            
            if 'operating_cash_flow' in financial_data.columns and 'total_liabilities' in financial_data.columns:
                factors['CASH_FLOW_TO_DEBT'] = self.calculator.calc_cash_flow_to_debt(
                    financial_data['operating_cash_flow'].values,
                    financial_data['total_liabilities'].values
                )
        
        # 构建结果DataFrame
        result_df = pd.DataFrame(factors, index=financial_data.index)
        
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
            # 盈利质量因子
            "ROIC": "投入资本回报率 - EBIT/(总资产-流动负债)，衡量资本运用效率",
            "ROE": "净资产收益率 - 净利润/股东权益，衡量股东资本回报",
            "ROE_GROWTH": "ROE增长率 - ROE的变化率，反映盈利能力趋势",
            "PROFIT_CASH_RATIO": "净利润现金含量 - 经营现金流/净利润，衡量盈利质量",
            "GROSS_MARGIN": "毛利率 - (营收-成本)/营收，衡量产品盈利能力",
            "OPERATING_MARGIN": "营业利润率 - 营业利润/营收，衡量经营盈利能力",
            
            # 成长因子
            "REVENUE_GROWTH": "营收增长率 - 营收同比变化率",
            "NET_PROFIT_GROWTH": "净利润增长率 - 净利润同比变化率",
            "NON_GAAP_PROFIT_GROWTH": "扣非净利润增长率 - 扣非净利润同比变化率",
            "EBITDA_GROWTH": "EBITDA增长率 - EBITDA同比变化率",
            
            # 估值因子
            "PE": "市盈率 - 市值/净利润，衡量估值水平",
            "PB": "市净率 - 市值/股东权益，衡量估值水平",
            "PS": "市销率 - 市值/营收，衡量估值水平",
            "EV_EBITDA": "企业价值/EBITDA，衡量企业整体估值",
            "PEG": "市盈率相对盈利增长比率 - PE/(净利润增长率*100)",
            
            # 运营效率因子
            "ASSET_TURNOVER": "资产周转率 - 营收/总资产，衡量资产利用效率",
            "INVENTORY_TURNOVER": "存货周转率 - 营业成本/存货，衡量存货管理效率",
            "RECEIVABLES_TURNOVER": "应收账款周转率 - 营收/应收账款，衡量应收账款管理效率",
            "OPERATING_CYCLE": "营业周期 - 存货周转天数+应收账款周转天数",
            
            # 财务健康因子
            "DEBT_TO_ASSETS": "资产负债率 - 总负债/总资产，衡量负债水平",
            "CURRENT_RATIO": "流动比率 - 流动资产/流动负债，衡量短期偿债能力",
            "QUICK_RATIO": "速动比率 - (流动资产-存货)/流动负债，衡量短期偿债能力",
            "INTEREST_COVERAGE": "利息保障倍数 - EBIT/利息费用，衡量偿债能力",
            "CASH_FLOW_TO_DEBT": "现金流对负债比率 - 经营现金流/总负债，衡量偿债能力"
        }
        
        # 处理带周期后缀的因子名
        base_name = factor_name.split('_')[0] if '_' in factor_name and factor_name.split('_')[-1].endswith('Y') else factor_name
        return descriptions.get(base_name, f"未知因子: {factor_name}")


def generate_sample_financial_data(n_periods: int = 20) -> pd.DataFrame:
    """
    生成样本财务数据用于测试
    
    Args:
        n_periods: 数据期数
        
    Returns:
        包含财务数据的DataFrame
    """
    np.random.seed(42)
    
    # 生成基础数据
    dates = pd.date_range(start='2018-01-01', periods=n_periods, freq='Q')
    
    # 生成财务指标
    revenue = 10000 + np.cumsum(np.random.randn(n_periods) * 1000 + 500)
    cost_of_sales = revenue * (0.6 + np.random.randn(n_periods) * 0.05)
    gross_profit = revenue - cost_of_sales
    operating_profit = gross_profit * (0.4 + np.random.randn(n_periods) * 0.05)
    ebit = operating_profit * (1.1 + np.random.randn(n_periods) * 0.05)
    ebitda = ebit + np.random.randn(n_periods) * 500 + 1000
    net_profit = ebit * (0.7 + np.random.randn(n_periods) * 0.05)
    non_gaap_profit = net_profit * (0.95 + np.random.randn(n_periods) * 0.03)
    operating_cash_flow = net_profit * (1.2 + np.random.randn(n_periods) * 0.1)
    
    total_assets = 50000 + np.cumsum(np.random.randn(n_periods) * 2000 + 1000)
    current_assets = total_assets * (0.6 + np.random.randn(n_periods) * 0.05)
    inventory = current_assets * (0.3 + np.random.randn(n_periods) * 0.05)
    receivables = current_assets * (0.25 + np.random.randn(n_periods) * 0.05)
    total_liabilities = total_assets * (0.5 + np.random.randn(n_periods) * 0.05)
    current_liabilities = total_liabilities * (0.6 + np.random.randn(n_periods) * 0.05)
    equity = total_assets - total_liabilities
    
    market_cap = net_profit * (15 + np.random.randn(n_periods) * 3)
    enterprise_value = market_cap + total_liabilities - current_assets
    
    interest_expense = total_liabilities * (0.05 + np.random.randn(n_periods) * 0.01)
    
    # 创建DataFrame
    data = {
        'revenue': revenue,
        'cost_of_sales': cost_of_sales,
        'gross_profit': gross_profit,
        'operating_profit': operating_profit,
        'ebit': ebit,
        'ebitda': ebitda,
        'net_profit': net_profit,
        'non_gaap_profit': non_gaap_profit,
        'operating_cash_flow': operating_cash_flow,
        'total_assets': total_assets,
        'current_assets': current_assets,
        'inventory': inventory,
        'receivables': receivables,
        'total_liabilities': total_liabilities,
        'current_liabilities': current_liabilities,
        'equity': equity,
        'market_cap': market_cap,
        'enterprise_value': enterprise_value,
        'interest_expense': interest_expense
    }
    
    df = pd.DataFrame(data, index=dates)
    return df


if __name__ == "__main__":
    """测试代码"""
    print("=" * 60)
    print("财务因子挖掘模块测试")
    print("=" * 60)
    
    # 生成测试数据
    financial_data = generate_sample_financial_data(20)
    print(f"生成测试数据: {len(financial_data)} 期")
    print(f"数据日期范围: {financial_data.index[0]} 到 {financial_data.index[-1]}")
    
    # 创建财务因子实例
    config = FinancialFactorsConfig()
    financial_factors = FinancialFactors(config)
    
    # 获取因子信息
    factor_names = financial_factors.get_factor_names()
    factor_count = financial_factors.get_factor_count()
    
    print(f"\n因子库信息:")
    print("-" * 50)
    print(f"因子总数: {factor_count}")
    print(f"因子列表 (前30个):")
    for i, name in enumerate(factor_names[:30]):
        print(f"  {i+1}. {name}: {financial_factors.get_factor_description(name)}")
    
    # 计算所有因子
    print(f"\n计算所有财务因子...")
    factors_df = financial_factors.calc_all_factors(financial_data)
    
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
