"""
ラベル付けモジュール - 分析結果の分類とカテゴリ化
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging

from config import LABELING_CONFIG

class PipsLabeler:
    """分析結果にラベルを付与するクラス"""
    
    def __init__(self,
                 fast_threshold: float = LABELING_CONFIG['FAST_THRESHOLD'],
                 slow_threshold: float = LABELING_CONFIG['SLOW_THRESHOLD'],
                 logger: Optional[logging.Logger] = None):
        """
        Args:
            fast_threshold: Fast分類の閾値（分位数）
            slow_threshold: Slow分類の閾値（分位数）
            logger: ロガー
        """
        self.fast_threshold = fast_threshold
        self.slow_threshold = slow_threshold
        self.logger = logger or logging.getLogger(__name__)
    
    def create_labels(self, results_df: pd.DataFrame) -> pd.DataFrame:
        """
        分析結果にラベルを付与
        
        Args:
            results_df: TickAnalyzer.analyze_pips_progression() の結果
            
        Returns:
            pd.DataFrame: ラベル付き分析結果
        """
        df = results_df.copy()
        
        # 目標未達成データは 'Failed' ラベル
        df['label'] = df['achieved'].apply(lambda x: 'Failed' if not x else None)
        
        # 達成データのみを対象に時間とTick数でラベル付け
        achieved_mask = df['achieved'] == True
        achieved_data = df[achieved_mask].copy()
        
        if len(achieved_data) == 0:
            self.logger.warning("目標達成データがないため、ラベル付けをスキップします")
            return df
        
        # 時間基準のラベル付け
        time_labels = self._create_time_labels(achieved_data['time_taken_seconds'])
        
        # Tick数基準のラベル付け
        tick_labels = self._create_tick_labels(achieved_data['tick_count'])
        
        # 複合ラベルの作成
        combined_labels = self._create_combined_labels(time_labels, tick_labels)
        
        # 元のデータフレームに結果を反映
        df.loc[achieved_mask, 'time_label'] = time_labels
        df.loc[achieved_mask, 'tick_label'] = tick_labels
        df.loc[achieved_mask, 'label'] = combined_labels
        
        # ラベル分布をログ出力
        self._log_label_distribution(df)
        
        return df
    
    def _create_time_labels(self, time_series: pd.Series) -> pd.Series:
        """時間に基づくラベル付け"""
        time_q_fast = time_series.quantile(self.fast_threshold)
        time_q_slow = time_series.quantile(self.slow_threshold)
        
        def categorize_time(time_val):
            if time_val <= time_q_fast:
                return 'Fast'
            elif time_val >= time_q_slow:
                return 'Slow'
            else:
                return 'Normal'
        
        return time_series.apply(categorize_time)
    
    def _create_tick_labels(self, tick_series: pd.Series) -> pd.Series:
        """Tick数に基づくラベル付け"""
        tick_q_fast = tick_series.quantile(self.fast_threshold)
        tick_q_slow = tick_series.quantile(self.slow_threshold)
        
        def categorize_tick(tick_val):
            if tick_val <= tick_q_fast:
                return 'Few'
            elif tick_val >= tick_q_slow:
                return 'Many'
            else:
                return 'Normal'
        
        return tick_series.apply(categorize_tick)
    
    def _create_combined_labels(self, 
                              time_labels: pd.Series, 
                              tick_labels: pd.Series) -> pd.Series:
        """時間とTick数の複合ラベル"""
        combined = []
        
        for time_label, tick_label in zip(time_labels, tick_labels):
            if time_label == 'Fast' and tick_label == 'Few':
                combined.append('Optimal')  # 高効率
            elif time_label == 'Fast':
                combined.append('FastTime')
            elif tick_label == 'Few':
                combined.append('FewTicks')
            elif time_label == 'Slow' and tick_label == 'Many':
                combined.append('Inefficient')  # 低効率
            elif time_label == 'Slow':
                combined.append('SlowTime')
            elif tick_label == 'Many':
                combined.append('ManyTicks')
            else:
                combined.append('Normal')
        
        return pd.Series(combined, index=time_labels.index)
    
    def _log_label_distribution(self, df: pd.DataFrame) -> None:
        """ラベル分布をログ出力"""
        label_counts = df['label'].value_counts()
        total = len(df)
        
        self.logger.info("ラベル分布:")
        for label, count in label_counts.items():
            percentage = count / total * 100
            self.logger.info(f"  {label}: {count}件 ({percentage:.1f}%)")
    
    def analyze_label_characteristics(self, labeled_df: pd.DataFrame) -> Dict:
        """
        ラベル別の特性分析
        
        Args:
            labeled_df: ラベル付きデータ
            
        Returns:
            dict: ラベル別統計
        """
        achieved_data = labeled_df[labeled_df['achieved'] == True].copy()
        
        if len(achieved_data) == 0:
            return {'error': '分析対象データがありません'}
        
        label_stats = {}
        
        for label in achieved_data['label'].unique():
            if pd.isna(label):
                continue
                
            label_data = achieved_data[achieved_data['label'] == label]
            
            stats = {
                'count': len(label_data),
                'percentage': len(label_data) / len(achieved_data) * 100,
                'tick_count': {
                    'mean': label_data['tick_count'].mean(),
                    'median': label_data['tick_count'].median(),
                    'std': label_data['tick_count'].std()
                },
                'time_taken': {
                    'mean': label_data['time_taken_seconds'].mean(),
                    'median': label_data['time_taken_seconds'].median(),
                    'std': label_data['time_taken_seconds'].std()
                },
                'overshoot': {
                    'mean': label_data['overshoot_pips'].mean(),
                    'median': label_data['overshoot_pips'].median()
                }
            }
            
            label_stats[label] = stats
        
        return label_stats
    
    def create_performance_score(self, labeled_df: pd.DataFrame) -> pd.DataFrame:
        """
        パフォーマンススコアを計算
        
        Args:
            labeled_df: ラベル付きデータ
            
        Returns:
            pd.DataFrame: スコア付きデータ
        """
        df = labeled_df.copy()
        achieved_data = df[df['achieved'] == True].copy()
        
        if len(achieved_data) == 0:
            df['performance_score'] = 0
            return df
        
        # 正規化スコアの計算（0-100点）
        # 時間スコア（短いほど高得点）
        time_normalized = 1 - (achieved_data['time_taken_seconds'] - achieved_data['time_taken_seconds'].min()) / \
                         (achieved_data['time_taken_seconds'].max() - achieved_data['time_taken_seconds'].min())
        
        # Tick数スコア（少ないほど高得点）
        tick_normalized = 1 - (achieved_data['tick_count'] - achieved_data['tick_count'].min()) / \
                         (achieved_data['tick_count'].max() - achieved_data['tick_count'].min())
        
        # オーバーシュートペナルティ（少ないほど良い）
        overshoot_penalty = achieved_data['overshoot_pips'] / achieved_data['overshoot_pips'].max()
        
        # 総合スコア計算（時間40%、Tick数40%、オーバーシュート20%）
        performance_score = (time_normalized * 0.4 + tick_normalized * 0.4 - overshoot_penalty * 0.2) * 100
        performance_score = performance_score.clip(0, 100)  # 0-100の範囲に制限
        
        # 結果を元のデータフレームに反映
        df['performance_score'] = 0  # 未達成データは0点
        df.loc[achieved_data.index, 'performance_score'] = performance_score
        
        return df
    
    def export_labeled_data(self, labeled_df: pd.DataFrame, filename: str) -> None:
        """
        ラベル付きデータをエクスポート
        
        Args:
            labeled_df: ラベル付きデータ
            filename: 出力ファイル名
        """
        from config import DATA_PATHS
        
        output_path = DATA_PATHS['output'] / filename
        
        # 主要な情報のみを抽出
        export_columns = [
            'start_time', 'start_price', 'end_time', 'end_price',
            'tick_count', 'time_taken_seconds', 'achieved',
            'label', 'time_label', 'tick_label', 'performance_score'
        ]
        
        # 存在するカラムのみを選択
        available_columns = [col for col in export_columns if col in labeled_df.columns]
        export_df = labeled_df[available_columns].copy()
        
        if filename.endswith('.csv'):
            export_df.to_csv(output_path, index=False)
        elif filename.endswith('.xlsx'):
            export_df.to_excel(output_path, index=False)
        else:
            raise ValueError(f"サポートされていないファイル形式: {filename}")
        
        self.logger.info(f"ラベル付きデータを出力しました: {output_path}")