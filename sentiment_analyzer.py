#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股市场情绪量化分析系统
基于全市场5000+股票的7维度实时计算情绪评分
"""

import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import json
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class MarketSentimentAnalyzer:
    """市场情绪分析器"""
    
    def __init__(self, use_cache=True, cache_dir='./data_cache'):
        """
        初始化分析器
        
        Args:
            use_cache: 是否使用缓存
            cache_dir: 缓存目录
        """
        self.use_cache = use_cache
        self.cache_dir = cache_dir
        self.stock_codes = []
        
        # 确保缓存目录存在
        if use_cache and not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        
        # 加载股票代码
        self._load_stock_codes()
    
    def _load_stock_codes(self):
        """加载股票代码列表"""
        try:
            stock_info = ak.stock_info_a_code_name()
            self.stock_codes = stock_info['code'].tolist()
            logger.info(f"加载股票代码完成，共 {len(self.stock_codes)} 只股票")
        except Exception as e:
            logger.error(f"加载股票代码失败: {e}")
            # 使用示例代码作为后备
            self.stock_codes = ['000001', '000002', '600000', '600036']
    
    def fetch_market_data(self, sample_size=100, use_sample=True):
        """
        获取市场数据
        
        Args:
            sample_size: 采样数量（如果use_sample=True）
            use_sample: 是否使用采样（加速测试）
            
        Returns:
            pandas.DataFrame: 市场数据
        """
        cache_file = None
        if self.use_cache:
            today = datetime.now().strftime('%Y-%m-%d')
            cache_file = os.path.join(self.cache_dir, f'market_data_{today}.csv')
            
            # 检查缓存
            if os.path.exists(cache_file):
                try:
                    df = pd.read_csv(cache_file)
                    logger.info(f"从缓存加载市场数据: {cache_file}")
                    return df
                except Exception as e:
                    logger.error(f"加载缓存失败: {e}")
        
        # 确定要获取的股票代码
        if use_sample and len(self.stock_codes) > sample_size:
            target_codes = np.random.choice(self.stock_codes, sample_size, replace=False)
        else:
            target_codes = self.stock_codes
        
        all_data = []
        success_count = 0
        
        logger.info(f"开始获取市场数据，目标数量: {len(target_codes)}")
        
        for i, code in enumerate(target_codes):
            try:
                # 获取实时数据
                df = ak.stock_zh_a_spot_em(symbol=code)
                
                if not df.empty:
                    # 提取关键数据
                    row = df.iloc[0]
                    all_data.append({
                        'code': code,
                        'name': row['名称'],
                        'close': float(row['最新价']),
                        'change_pct': float(row['涨跌幅']),
                        'volume': float(row['成交量']),
                        'turnover': float(row['成交额'])
                    })
                    success_count += 1
                
                # 进度提示
                if (i + 1) % 10 == 0:
                    logger.info(f"数据获取进度: {i+1}/{len(target_codes)}")
                    
            except Exception as e:
                logger.debug(f"获取股票 {code} 数据失败: {e}")
                continue
        
        logger.info(f"数据获取完成，成功: {success_count}/{len(target_codes)}")
        
        if not all_data:
            logger.warning("未获取到任何数据，返回空DataFrame")
            return pd.DataFrame()
        
        result_df = pd.DataFrame(all_data)
        
        # 保存到缓存
        if self.use_cache and cache_file:
            try:
                result_df.to_csv(cache_file, index=False)
                logger.info(f"市场数据已缓存: {cache_file}")
            except Exception as e:
                logger.error(f"缓存保存失败: {e}")
        
        return result_df
    
    def calculate_sentiment_score(self, market_data):
        """
        计算7维度情绪评分
        
        Args:
            market_data: 市场数据DataFrame
            
        Returns:
            dict: 包含总分、各维度分和统计信息
        """
        if len(market_data) == 0:
            logger.warning("市场数据为空，返回默认评分")
            return {
                'total_score': 50.0,
                'dimension_scores': [],
                'market_stats': {},
                'error': '市场数据为空'
            }
        
        scores = []
        market_stats = {}
        
        total = len(market_data)
        market_stats['total_stocks'] = total
        
        # 1. 涨跌家数比 (20%)
        gainers = len(market_data[market_data['change_pct'] > 0])
        losers = total - gainers
        gain_ratio = gainers / total if total > 0 else 0
        score_gain_ratio = gain_ratio * 100
        scores.append(('涨跌家数比', score_gain_ratio, 0.2))
        market_stats['gainers'] = gainers
        market_stats['losers'] = losers
        market_stats['gain_ratio'] = round(gain_ratio * 100, 2)
        
        # 2. 平均涨幅 (20%)
        avg_change = market_data['change_pct'].mean()
        # 归一化：假设-5%到+5%映射到0-100分
        score_avg_change = min(100, max(0, (avg_change + 5) * 10))
        scores.append(('平均涨幅', score_avg_change, 0.2))
        market_stats['avg_change'] = round(avg_change, 2)
        
        # 3. 涨停/跌停比 (15%)
        limit_up = len(market_data[market_data['change_pct'] >= 9.8])
        limit_down = len(market_data[market_data['change_pct'] <= -9.8])
        limit_total = limit_up + limit_down
        limit_ratio = limit_up / (limit_total + 1e-6)  # 避免除零
        score_limit_ratio = limit_ratio * 100
        scores.append(('涨停跌停比', score_limit_ratio, 0.15))
        market_stats['limit_up'] = limit_up
        market_stats['limit_down'] = limit_down
        
        # 4. 强势股占比 (15%)
        # 定义强势股：涨幅超过3%
        strong_stocks = len(market_data[market_data['change_pct'] > 3])
        strong_ratio = strong_stocks / total if total > 0 else 0
        score_strong_ratio = strong_ratio * 100
        scores.append(('强势股占比', score_strong_ratio, 0.15))
        market_stats['strong_stocks'] = strong_stocks
        market_stats['strong_ratio'] = round(strong_ratio * 100, 2)
        
        # 5. 成交活跃度 (10%)
        # 简化：使用成交量中位数与均值比
        if 'volume' in market_data.columns:
            volume_median = market_data['volume'].median()
            volume_mean = market_data['volume'].mean()
            volume_ratio = volume_median / (volume_mean + 1e-6)
            score_volume = min(100, volume_ratio * 50)  # 简单映射
        else:
            score_volume = 50  # 默认值
        scores.append(('成交活跃度', score_volume, 0.1))
        
        # 6. 波动率 (10%)
        # 简化：使用涨跌幅标准差
        if len(market_data) > 1:
            volatility = market_data['change_pct'].std()
            # 波动率越低越好，反比例映射
            score_volatility = max(0, 100 - min(100, volatility * 10))
        else:
            score_volatility = 50
        scores.append(('波动率', score_volatility, 0.1))
        
        # 7. 趋势强度 (10%)
        # 简化：如果平均涨幅为正，则趋势向上
        trend_strength = 50 + (avg_change * 2)  # 每1%涨幅加2分
        score_trend = min(100, max(0, trend_strength))
        scores.append(('趋势强度', score_trend, 0.1))
        
        # 计算加权总分
        total_score = sum(score * weight for _, score, weight in scores)
        
        result = {
            'total_score': round(total_score, 1),
            'dimension_scores': scores,
            'market_stats': market_stats,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        return result
    
    def get_sentiment_level(self, score):
        """
        根据评分获取情绪等级
        
        Args:
            score: 情绪评分 (0-100)
            
        Returns:
            tuple: (情绪等级, 操作建议)
        """
        if score >= 80:
            return '极度乐观', '市场过热，注意回调风险'
        elif score >= 65:
            return '乐观', '市场偏强，可积极参与'
        elif score >= 55:
            return '偏乐观', '市场健康，趋势向上'
        elif score >= 45:
            return '中性', '市场震荡，方向不明'
        elif score >= 30:
            return '悲观', '市场偏弱，谨慎操作'
        else:
            return '极度悲观', '市场超跌，机会渐现'
    
    def generate_report(self, result):
        """
        生成分析报告
        
        Args:
            result: calculate_sentiment_score返回的结果
            
        Returns:
            str: 格式化报告
        """
        if 'error' in result:
            return f"分析失败: {result['error']}"
        
        report = []
        report.append("=" * 50)
        report.append("A股市场情绪分析报告")
        report.append("=" * 50)
        report.append(f"分析时间: {result.get('timestamp', 'N/A')}")
        report.append(f"样本数量: {result['market_stats'].get('total_stocks', 0)}")
        report.append("")
        
        # 显示总分
        total_score = result['total_score']
        level, suggestion = self.get_sentiment_level(total_score)
        report.append(f"📊 市场情绪评分: {total_score}/100")
        report.append(f"📈 情绪等级: {level}")
        report.append(f"💡 操作建议: {suggestion}")
        report.append("")
        
        # 显示维度分
        report.append("各维度评分:")
        for name, score, weight in result['dimension_scores']:
            report.append(f"  • {name}: {score:.1f}分 (权重{weight*100:.0f}%)")
        report.append("")
        
        # 显示市场统计
        stats = result['market_stats']
        report.append("市场统计:")
        if 'gainers' in stats:
            report.append(f"  • 上涨家数: {stats['gainers']}")
            report.append(f"  • 下跌家数: {stats['losers']}")
            report.append(f"  • 涨跌比例: {stats.get('gain_ratio', 0):.1f}%")
        if 'avg_change' in stats:
            report.append(f"  • 平均涨幅: {stats['avg_change']:.2f}%")
        if 'limit_up' in stats:
            report.append(f"  • 涨停数: {stats['limit_up']}")
            report.append(f"  • 跌停数: {stats['limit_down']}")
        if 'strong_stocks' in stats:
            report.append(f"  • 强势股: {stats['strong_stocks']}只 ({stats.get('strong_ratio', 0):.1f}%)")
        
        report.append("=" * 50)
        
        return "\n".join(report)


def main():
    """主函数：演示使用"""
    print("🔥 A股市场情绪量化分析系统")
    print("=" * 50)
    
    # 创建分析器
    analyzer = MarketSentimentAnalyzer(use_cache=True)
    
    # 获取数据
    print("正在获取市场数据...")
    data = analyzer.fetch_market_data(sample_size=50, use_sample=True)
    
    if len(data) == 0:
        print("⚠️  获取数据失败，使用模拟数据演示")
        # 创建模拟数据
        np.random.seed(42)
        data = pd.DataFrame({
            'code': [f'{i:06d}' for i in range(50)],
            'name': [f'股票{i}' for i in range(50)],
            'change_pct': np.random.uniform(-5, 5, 50),
            'volume': np.random.uniform(10000, 1000000, 50)
        })
    
    # 计算情绪评分
    print("正在计算情绪评分...")
    result = analyzer.calculate_sentiment_score(data)
    
    # 生成报告
    report = analyzer.generate_report(result)
    print(report)
    
    # 保存结果
    output_file = 'sentiment_result.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"结果已保存到: {output_file}")


if __name__ == "__main__":
    main()