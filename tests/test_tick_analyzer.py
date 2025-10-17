"""
TickAnalyzerのテスト
"""
import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
from pathlib import Path

# テスト対象をインポート
sys.path.append(str(Path(__file__).parent.parent))
from src.tick_analyzer import TickAnalyzer

class TestTickAnalyzer(unittest.TestCase):
    """TickAnalyzerクラスのテスト"""
    
    def setUp(self):
        """テスト前の準備"""
        self.analyzer = TickAnalyzer(target_pips=20, pip_size=0.0001)
        
        # テスト用データの作成
        timestamps = pd.date_range('2024-01-01 09:00:00', periods=100, freq='1S')
        
        # 20pips上昇するパターンのデータ
        prices = []
        base_price = 110.0000
        
        for i in range(100):
            if i < 50:
                # 最初の50ポイントで20pips上昇
                price = base_price + (i * 0.0004)  # 徐々に上昇
            else:
                # 残りは横ばい
                price = base_price + 0.0200
            prices.append(price)
        
        self.test_data = pd.DataFrame({
            'timestamp': timestamps,
            'price': prices
        })
    
    def test_analyze_pips_progression_basic(self):
        """基本的な分析機能のテスト"""
        results = self.analyzer.analyze_pips_progression(self.test_data)
        
        # 結果の基本チェック
        self.assertIsInstance(results, pd.DataFrame)
        self.assertGreater(len(results), 0)
        
        # 必要な列が存在するかチェック
        required_columns = [
            'start_time', 'start_price', 'tick_count', 
            'time_taken_seconds', 'achieved'
        ]
        for col in required_columns:
            self.assertIn(col, results.columns)
        
        # 少なくとも一部は目標達成しているはず
        achieved_count = results['achieved'].sum()
        self.assertGreater(achieved_count, 0)
    
    def test_calculate_statistics(self):
        """統計計算のテスト"""
        results = self.analyzer.analyze_pips_progression(self.test_data)
        stats = self.analyzer.calculate_statistics(results)
        
        # 統計情報の基本構造チェック
        self.assertIn('total_samples', stats)
        self.assertIn('achieved_count', stats)
        self.assertIn('success_rate', stats)
        self.assertIn('tick_count_stats', stats)
        self.assertIn('time_stats', stats)
        
        # 値の妥当性チェック
        self.assertIsInstance(stats['total_samples'], int)
        self.assertIsInstance(stats['achieved_count'], int)
        self.assertGreaterEqual(stats['success_rate'], 0)
        self.assertLessEqual(stats['success_rate'], 1)
    
    def test_empty_data_handling(self):
        """空データの処理テスト"""
        empty_data = pd.DataFrame(columns=['timestamp', 'price'])
        results = self.analyzer.analyze_pips_progression(empty_data)
        
        self.assertEqual(len(results), 0)
        
        stats = self.analyzer.calculate_statistics(results)
        self.assertIn('error', stats)
    
    def test_find_optimal_patterns(self):
        """最適パターン検出のテスト"""
        results = self.analyzer.analyze_pips_progression(self.test_data)
        patterns = self.analyzer.find_optimal_patterns(results)
        
        if 'error' not in patterns:
            self.assertIn('most_efficient', patterns)
            self.assertIn('fastest', patterns)
            self.assertIn('least_ticks', patterns)

if __name__ == '__main__':
    unittest.main()