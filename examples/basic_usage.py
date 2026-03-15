#!/usr/bin/env python3
"""
基本使用示例
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sentiment_analyzer import MarketSentimentAnalyzer

def main():
    print("🎯 市场情绪分析示例")
    print("-" * 40)
    
    # 1. 创建分析器
    analyzer = MarketSentimentAnalyzer(use_cache=True)
    
    # 2. 获取数据（使用采样加速）
    print("步骤1: 获取市场数据...")
    data = analyzer.fetch_market_data(sample_size=100, use_sample=True)
    
    if len(data) == 0:
        print("⚠️  数据获取失败，创建模拟数据")
        import numpy as np
        import pandas as pd
        np.random.seed(2024)
        data = pd.DataFrame({
            'code': [f'{i:06d}' for i in range(100)],
            'name': [f'测试股票{i}' for i in range(100)],
            'change_pct': np.random.uniform(-4, 4, 100),
            'volume': np.random.uniform(50000, 5000000, 100)
        })
    
    print(f"✅ 获取到 {len(data)} 只股票数据")
    
    # 3. 计算情绪评分
    print("步骤2: 计算情绪评分...")
    result = analyzer.calculate_sentiment_score(data)
    
    # 4. 显示结果
    print("\n" + "=" * 50)
    print("📊 分析结果")
    print("=" * 50)
    
    total_score = result['total_score']
    level, suggestion = analyzer.get_sentiment_level(total_score)
    
    print(f"综合情绪分: {total_score}/100")
    print(f"情绪等级: {level}")
    print(f"操作建议: {suggestion}")
    
    print("\n📈 各维度评分:")
    for name, score, weight in result['dimension_scores']:
        print(f"  • {name}: {score:.1f}分 (权重{weight*100:.0f}%)")
    
    print("\n📊 市场统计:")
    stats = result['market_stats']
    if 'gainers' in stats:
        print(f"  • 上涨: {stats['gainers']}只, 下跌: {stats['losers']}只")
        print(f"  • 涨跌比: {stats.get('gain_ratio', 0):.1f}%")
    if 'avg_change' in stats:
        print(f"  • 平均涨幅: {stats['avg_change']:.2f}%")
    if 'limit_up' in stats:
        print(f"  • 涨停: {stats['limit_up']}只, 跌停: {stats['limit_down']}只")
    
    print("\n💡 如何使用:")
    print("1. API数据服务: 99元/月起 (提供实时情绪数据接口)")
    print("2. 定制监控脚本: 500元起 (根据策略开发)")
    print("3. 数据报告订阅: 99元/周 (每日推送分析报告)")
    print("\n🔗 详细: http://43.128.77.89:8081/")
    print("=" * 50)

if __name__ == "__main__":
    main()