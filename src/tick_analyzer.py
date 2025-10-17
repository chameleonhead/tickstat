"""
Tick分析モジュール - 20pips上昇までのTick数計測
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

from config import ANALYSIS_CONFIG

class TickAnalyzer:
    """Tickデータの分析を行うクラス"""
    
    def __init__(self, 
                 target_pips: int = ANALYSIS_CONFIG['TARGET_PIPS'],
                 pip_size: float = ANALYSIS_CONFIG['PIP_SIZE'],
                 logger: Optional[logging.Logger] = None):
        """
        Args:
            target_pips: 目標pip数
            pip_size: 1pipのサイズ
            logger: ロガー
        """
        self.target_pips = target_pips
        self.pip_size = pip_size
        self.target_price_move = target_pips * pip_size
        self.logger = logger or logging.getLogger(__name__)
    
    def analyze_pips_progression(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        各時点から20pips上昇までのTick数と時間を計算
        
        Args:
            df: Tickデータ（timestamp, price列が必要）
        
        Returns:
            pd.DataFrame: 分析結果
        """
        results = []
        
        self.logger.info(f"Pips進行分析開始: {len(df)}件のTickデータ")
        
        for i in range(len(df) - 1):  # 最後の行は除く
            start_time = df.iloc[i]['timestamp']
            start_price = df.iloc[i]['price']
            target_price = start_price + self.target_price_move
            
            # 目標価格に到達する最初のTick を探す
            future_data = df.iloc[i+1:].copy()
            target_reached = future_data[future_data['price'] >= target_price]
            
            if len(target_reached) > 0:
                # 目標到達した場合
                end_idx = target_reached.index[0]
                end_time = target_reached.iloc[0]['timestamp']
                end_price = target_reached.iloc[0]['price']
                
                tick_count = end_idx - df.index[i]
                time_taken = (end_time - start_time).total_seconds()
                
                result = {
                    'start_idx': df.index[i],
                    'start_time': start_time,
                    'start_price': start_price,
                    'end_idx': end_idx,
                    'end_time': end_time,
                    'end_price': end_price,
                    'target_price': target_price,
                    'tick_count': tick_count,
                    'time_taken_seconds': time_taken,
                    'achieved': True,
                    'actual_pips': (end_price - start_price) / self.pip_size,
                    'overshoot_pips': max(0, (end_price - target_price) / self.pip_size)
                }
            else:
                # 目標未達成の場合
                result = {
                    'start_idx': df.index[i],
                    'start_time': start_time,
                    'start_price': start_price,
                    'end_idx': None,
                    'end_time': None,
                    'end_price': None,
                    'target_price': target_price,
                    'tick_count': None,
                    'time_taken_seconds': None,
                    'achieved': False,
                    'actual_pips': None,
                    'overshoot_pips': None
                }
            
            results.append(result)
            
            if (i + 1) % 1000 == 0:
                self.logger.info(f"進捗: {i+1}/{len(df)} ({(i+1)/len(df)*100:.1f}%)")
        
        results_df = pd.DataFrame(results)
        self.logger.info(f"分析完了: 成功率 {results_df['achieved'].mean():.2%}")
        
        return results_df
    
    def calculate_statistics(self, results_df: pd.DataFrame) -> Dict:
        """
        分析結果の統計情報を計算
        
        Args:
            results_df: analyze_pips_progression の結果
            
        Returns:
            dict: 統計情報
        """
        achieved_data = results_df[results_df['achieved'] == True].copy()
        
        if len(achieved_data) == 0:
            return {'error': '目標達成データがありません'}
        
        stats = {
            'total_samples': len(results_df),
            'achieved_count': len(achieved_data),
            'success_rate': len(achieved_data) / len(results_df),
            
            'tick_count_stats': {
                'mean': achieved_data['tick_count'].mean(),
                'median': achieved_data['tick_count'].median(),
                'std': achieved_data['tick_count'].std(),
                'min': achieved_data['tick_count'].min(),
                'max': achieved_data['tick_count'].max(),
                'q25': achieved_data['tick_count'].quantile(0.25),
                'q75': achieved_data['tick_count'].quantile(0.75)
            },
            
            'time_stats': {
                'mean_seconds': achieved_data['time_taken_seconds'].mean(),
                'median_seconds': achieved_data['time_taken_seconds'].median(),
                'std_seconds': achieved_data['time_taken_seconds'].std(),
                'min_seconds': achieved_data['time_taken_seconds'].min(),
                'max_seconds': achieved_data['time_taken_seconds'].max(),
                'q25_seconds': achieved_data['time_taken_seconds'].quantile(0.25),
                'q75_seconds': achieved_data['time_taken_seconds'].quantile(0.75)
            },
            
            'overshoot_stats': {
                'mean_pips': achieved_data['overshoot_pips'].mean(),
                'median_pips': achieved_data['overshoot_pips'].median(),
                'max_pips': achieved_data['overshoot_pips'].max()
            }
        }
        
        return stats
    
    def analyze_by_timeframe(self, 
                           df: pd.DataFrame,
                           timeframe: str = '1H') -> pd.DataFrame:
        """
        時間枠別の分析
        
        Args:
            df: Tickデータ
            timeframe: 時間枠（'1H', '1D'等）
            
        Returns:
            pd.DataFrame: 時間枠別統計
        """
        results_df = self.analyze_pips_progression(df)
        achieved_data = results_df[results_df['achieved'] == True].copy()
        
        if len(achieved_data) == 0:
            return pd.DataFrame()
        
        # 時間枠でグループ化
        achieved_data['timeframe'] = achieved_data['start_time'].dt.floor(timeframe)
        
        timeframe_stats = achieved_data.groupby('timeframe').agg({
            'tick_count': ['count', 'mean', 'median', 'std'],
            'time_taken_seconds': ['mean', 'median', 'std'],
            'overshoot_pips': ['mean', 'median']
        }).round(2)
        
        # カラム名を平坦化
        timeframe_stats.columns = ['_'.join(col) for col in timeframe_stats.columns]
        
        return timeframe_stats
    
    def find_optimal_patterns(self, results_df: pd.DataFrame) -> Dict:
        """
        効率的なパターンを特定
        
        Args:
            results_df: 分析結果
            
        Returns:
            dict: パターン分析結果
        """
        achieved_data = results_df[results_df['achieved'] == True].copy()
        
        if len(achieved_data) == 0:
            return {'error': '分析対象データがありません'}
        
        # 効率性指標を計算
        achieved_data['efficiency'] = self.target_pips / achieved_data['tick_count']
        achieved_data['speed'] = self.target_pips / (achieved_data['time_taken_seconds'] / 60)  # pips per minute
        
        # パターンを特定
        patterns = {
            'most_efficient': {
                'criteria': 'highest efficiency (pips/tick)',
                'sample': achieved_data.loc[achieved_data['efficiency'].idxmax()].to_dict()
            },
            'fastest': {
                'criteria': 'shortest time',
                'sample': achieved_data.loc[achieved_data['time_taken_seconds'].idxmin()].to_dict()  
            },
            'least_ticks': {
                'criteria': 'fewest ticks',
                'sample': achieved_data.loc[achieved_data['tick_count'].idxmin()].to_dict()
            },
            'highest_speed': {
                'criteria': 'highest speed (pips/minute)',
                'sample': achieved_data.loc[achieved_data['speed'].idxmax()].to_dict()
            }
        }
        
        # 時間帯別分析
        achieved_data['hour'] = achieved_data['start_time'].dt.hour
        hourly_performance = achieved_data.groupby('hour').agg({
            'tick_count': 'mean',
            'time_taken_seconds': 'mean',
            'efficiency': 'mean',
            'speed': 'mean'
        }).round(3)
        
        patterns['hourly_analysis'] = hourly_performance.to_dict()
        
        return patterns