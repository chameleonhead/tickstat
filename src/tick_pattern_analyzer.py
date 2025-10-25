"""
Tickパターン分析モジュール - 単位時間でのティック方向性と累積幅分析
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import logging
from datetime import timedelta

class TickPatternAnalyzer:
    """ティック単位での価格変動パターンを分析するクラス"""
    
    def __init__(self, 
                 pip_size: float = 0.01,
                 logger: Optional[logging.Logger] = None):
        """
        Args:
            pip_size: 1pipのサイズ
            logger: ロガー
        """
        self.pip_size = pip_size
        self.logger = logger or logging.getLogger(__name__)
    
    def calculate_tick_movements(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        各ティックでの価格変動を計算
        
        Args:
            df: Tickデータ（timestamp, price列が必要）
        
        Returns:
            pd.DataFrame: ティック変動情報付きデータ
        """
        tick_df = df.copy()
        
        # 前ティックとの価格差分を計算
        tick_df['price_diff'] = tick_df['price'].diff()
        tick_df['price_diff_pips'] = tick_df['price_diff'] / self.pip_size
        
        # 変動方向を分類
        tick_df['movement_direction'] = np.where(
            tick_df['price_diff'] > 0, 'up',
            np.where(tick_df['price_diff'] < 0, 'down', 'unchanged')
        )
        
        # 変動の絶対値（幅）
        tick_df['movement_magnitude'] = abs(tick_df['price_diff'])
        tick_df['movement_magnitude_pips'] = abs(tick_df['price_diff_pips'])
        
        # 最初の行（NaN）を除去
        tick_df = tick_df.dropna().reset_index(drop=True)
        
        self.logger.info(f"ティック変動計算完了: {len(tick_df)}件")
        
        return tick_df
    
    def analyze_time_window_patterns(self, 
                                   tick_df: pd.DataFrame,
                                   window_size: Union[int, str] = 60,
                                   window_type: str = 'seconds') -> pd.DataFrame:
        """
        指定時間窓でのティック変動パターンを分析
        
        Args:
            tick_df: calculate_tick_movements の結果
            window_size: 窓サイズ（秒数またはティック数）
            window_type: 'seconds', 'ticks', 'minutes'のいずれか
            
        Returns:
            pd.DataFrame: 時間窓別パターン分析結果
        """
        results = []
        
        if window_type == 'seconds':
            window_delta = timedelta(seconds=window_size)
        elif window_type == 'minutes':
            window_delta = timedelta(minutes=window_size)
        elif window_type == 'ticks':
            # ティック数ベースの窓（時間ベースではない）
            return self._analyze_tick_count_windows(tick_df, window_size)
        else:
            raise ValueError("window_type must be 'seconds', 'minutes', or 'ticks'")
        
        self.logger.info(f"時間窓パターン分析開始: {window_type}={window_size}")
        
        start_time = tick_df['timestamp'].min()
        end_time = tick_df['timestamp'].max()
        current_time = start_time
        
        window_count = 0
        while current_time + window_delta <= end_time:
            window_end = current_time + window_delta
            
            # 該当時間窓のデータを抽出
            window_data = tick_df[
                (tick_df['timestamp'] >= current_time) & 
                (tick_df['timestamp'] < window_end)
            ].copy()
            
            if len(window_data) > 0:
                pattern_result = self._analyze_window_pattern(window_data, current_time, window_end)
                results.append(pattern_result)
            
            current_time = window_end
            window_count += 1
            
            if window_count % 100 == 0:
                self.logger.info(f"進捗: {window_count}窓処理完了")
        
        results_df = pd.DataFrame(results)
        self.logger.info(f"時間窓分析完了: {len(results_df)}窓")
        
        return results_df
    
    def _analyze_tick_count_windows(self, tick_df: pd.DataFrame, tick_count: int) -> pd.DataFrame:
        """
        ティック数ベースの窓分析
        
        Args:
            tick_df: ティックデータ
            tick_count: 窓サイズ（ティック数）
            
        Returns:
            pd.DataFrame: ティック窓別分析結果
        """
        results = []
        
        for i in range(0, len(tick_df) - tick_count + 1, tick_count // 2):  # 50%オーバーラップ
            window_data = tick_df.iloc[i:i+tick_count].copy()
            
            if len(window_data) == tick_count:
                start_time = window_data['timestamp'].iloc[0]
                end_time = window_data['timestamp'].iloc[-1]
                
                pattern_result = self._analyze_window_pattern(window_data, start_time, end_time)
                pattern_result['window_type'] = 'ticks'
                pattern_result['window_size'] = tick_count
                results.append(pattern_result)
        
        return pd.DataFrame(results)
    
    def _analyze_window_pattern(self, window_data: pd.DataFrame, 
                              start_time: pd.Timestamp, 
                              end_time: pd.Timestamp) -> Dict:
        """
        単一時間窓のパターン分析
        
        Args:
            window_data: 窓内のティックデータ
            start_time: 窓開始時刻
            end_time: 窓終了時刻
            
        Returns:
            Dict: パターン分析結果
        """
        # 基本情報
        result = {
            'start_time': start_time,
            'end_time': end_time,
            'duration_seconds': (end_time - start_time).total_seconds(),
            'tick_count': len(window_data),
            'start_price': window_data['price'].iloc[0],
            'end_price': window_data['price'].iloc[-1],
        }
        
        # 全体的な価格変動
        result['total_price_change'] = result['end_price'] - result['start_price']
        result['total_price_change_pips'] = result['total_price_change'] / self.pip_size
        
        # 方向別集計
        up_moves = window_data[window_data['movement_direction'] == 'up']
        down_moves = window_data[window_data['movement_direction'] == 'down']
        unchanged_moves = window_data[window_data['movement_direction'] == 'unchanged']
        
        # 上昇パターン
        result['up_count'] = len(up_moves)
        result['up_total_magnitude'] = up_moves['movement_magnitude'].sum() if len(up_moves) > 0 else 0
        result['up_total_magnitude_pips'] = result['up_total_magnitude'] / self.pip_size
        result['up_avg_magnitude'] = up_moves['movement_magnitude'].mean() if len(up_moves) > 0 else 0
        result['up_avg_magnitude_pips'] = result['up_avg_magnitude'] / self.pip_size
        result['up_max_magnitude'] = up_moves['movement_magnitude'].max() if len(up_moves) > 0 else 0
        result['up_max_magnitude_pips'] = result['up_max_magnitude'] / self.pip_size
        
        # 下降パターン
        result['down_count'] = len(down_moves)
        result['down_total_magnitude'] = down_moves['movement_magnitude'].sum() if len(down_moves) > 0 else 0
        result['down_total_magnitude_pips'] = result['down_total_magnitude'] / self.pip_size
        result['down_avg_magnitude'] = down_moves['movement_magnitude'].mean() if len(down_moves) > 0 else 0
        result['down_avg_magnitude_pips'] = result['down_avg_magnitude'] / self.pip_size
        result['down_max_magnitude'] = down_moves['movement_magnitude'].max() if len(down_moves) > 0 else 0
        result['down_max_magnitude_pips'] = result['down_max_magnitude'] / self.pip_size
        
        # 変動なし
        result['unchanged_count'] = len(unchanged_moves)
        
        # パターン特徴量
        result['net_movement_count'] = result['up_count'] - result['down_count']
        result['net_movement_magnitude'] = result['up_total_magnitude'] - result['down_total_magnitude']
        result['net_movement_magnitude_pips'] = result['net_movement_magnitude'] / self.pip_size
        
        # 方向性の一致度（ネット変動 vs 累積変動の比較）
        if result['net_movement_magnitude'] != 0:
            result['directional_efficiency'] = abs(result['total_price_change']) / abs(result['net_movement_magnitude'])
        else:
            result['directional_efficiency'] = 0
        
        # 変動の不均等度（少数の大きな動きが支配的かどうか）
        total_abs_movement = result['up_total_magnitude'] + result['down_total_magnitude']
        if total_abs_movement > 0:
            result['major_move_dominance'] = abs(result['total_price_change']) / total_abs_movement
        else:
            result['major_move_dominance'] = 0
        
        # パターン分類
        result['pattern_type'] = self._classify_pattern(result)
        
        return result
    
    def _classify_pattern(self, pattern_result: Dict) -> str:
        """
        パターンを分類
        
        Args:
            pattern_result: パターン分析結果
            
        Returns:
            str: パターンタイプ
        """
        up_count = pattern_result['up_count']
        down_count = pattern_result['down_count']
        net_magnitude_pips = pattern_result['net_movement_magnitude_pips']
        total_change_pips = pattern_result['total_price_change_pips']
        dominance = pattern_result['major_move_dominance']
        
        # トレンド方向を判定
        if abs(total_change_pips) < 1:  # 1pip未満の変動
            trend = "sideways"
        elif total_change_pips > 0:
            trend = "uptrend"
        else:
            trend = "downtrend"
        
        # パターンタイプを判定
        if dominance > 0.7:  # 70%以上が一方向の大きな動き
            pattern_type = f"{trend}_dominant"
        elif up_count > down_count * 2:  # 上昇回数が圧倒的
            pattern_type = f"frequent_up_{trend}"
        elif down_count > up_count * 2:  # 下降回数が圧倒的
            pattern_type = f"frequent_down_{trend}"
        elif abs(up_count - down_count) <= 1:  # 回数がほぼ同じ
            pattern_type = f"balanced_{trend}"
        else:
            pattern_type = f"mixed_{trend}"
        
        return pattern_type
    
    def analyze_pattern_frequency(self, pattern_df: pd.DataFrame) -> Dict:
        """
        パターンの出現頻度を分析
        
        Args:
            pattern_df: analyze_time_window_patterns の結果
            
        Returns:
            Dict: パターン頻度分析結果
        """
        if len(pattern_df) == 0:
            return {'error': '分析対象データがありません'}
        
        frequency_analysis = {
            'total_windows': len(pattern_df),
            'pattern_distribution': pattern_df['pattern_type'].value_counts().to_dict(),
            'pattern_percentages': (pattern_df['pattern_type'].value_counts() / len(pattern_df) * 100).round(2).to_dict()
        }
        
        # 各パターンの特徴量統計
        pattern_stats = {}
        for pattern_type in pattern_df['pattern_type'].unique():
            pattern_data = pattern_df[pattern_df['pattern_type'] == pattern_type]
            
            pattern_stats[pattern_type] = {
                'count': len(pattern_data),
                'avg_up_count': pattern_data['up_count'].mean(),
                'avg_down_count': pattern_data['down_count'].mean(),
                'avg_net_movement_pips': pattern_data['net_movement_magnitude_pips'].mean(),
                'avg_total_change_pips': pattern_data['total_price_change_pips'].mean(),
                'avg_dominance': pattern_data['major_move_dominance'].mean(),
                'avg_directional_efficiency': pattern_data['directional_efficiency'].mean()
            }
        
        frequency_analysis['pattern_characteristics'] = pattern_stats
        
        # 成功パターンの特定（実際の価格変動が期待方向と一致）
        successful_patterns = self._identify_successful_patterns(pattern_df)
        frequency_analysis['successful_patterns'] = successful_patterns
        
        return frequency_analysis
    
    def _identify_successful_patterns(self, pattern_df: pd.DataFrame) -> Dict:
        """
        成功パターンを特定（ネット変動と実際の価格変動が一致）
        
        Args:
            pattern_df: パターン分析結果
            
        Returns:
            Dict: 成功パターン分析
        """
        # 方向性の一致を判定
        pattern_df = pattern_df.copy()
        pattern_df['direction_match'] = (
            (pattern_df['net_movement_magnitude_pips'] > 0) & (pattern_df['total_price_change_pips'] > 0)
        ) | (
            (pattern_df['net_movement_magnitude_pips'] < 0) & (pattern_df['total_price_change_pips'] < 0)
        )
        
        # 成功率を計算
        success_rate = pattern_df['direction_match'].mean()
        
        # パターン別成功率
        pattern_success_rates = pattern_df.groupby('pattern_type')['direction_match'].agg(['count', 'sum', 'mean']).round(3)
        pattern_success_rates.columns = ['total_count', 'success_count', 'success_rate']
        
        # 最も成功率の高いパターン
        best_patterns = pattern_success_rates.sort_values('success_rate', ascending=False).head(5)
        
        return {
            'overall_success_rate': success_rate,
            'pattern_success_rates': pattern_success_rates.to_dict(),
            'best_patterns': best_patterns.to_dict(),
            'total_analyzed': len(pattern_df)
        }
    
    def generate_pattern_insights(self, pattern_df: pd.DataFrame, frequency_analysis: Dict) -> str:
        """
        パターン分析の洞察レポートを生成
        
        Args:
            pattern_df: パターン分析結果
            frequency_analysis: 頻度分析結果
            
        Returns:
            str: 洞察レポート
        """
        report = []
        report.append("="*60)
        report.append("ティック変動パターン分析レポート")
        report.append("="*60)
        
        # 基本統計
        report.append(f"\n📊 基本統計:")
        report.append(f"  分析窓数: {frequency_analysis['total_windows']:,}")
        report.append(f"  平均ティック数/窓: {pattern_df['tick_count'].mean():.1f}")
        report.append(f"  平均継続時間: {pattern_df['duration_seconds'].mean():.1f}秒")
        
        # パターン分布
        report.append(f"\n🎯 パターン分布:")
        for pattern, percentage in frequency_analysis['pattern_percentages'].items():
            count = frequency_analysis['pattern_distribution'][pattern]
            report.append(f"  {pattern}: {count}回 ({percentage:.1f}%)")
        
        # 成功パターン
        successful = frequency_analysis['successful_patterns']
        report.append(f"\n✅ 成功パターン分析:")
        report.append(f"  全体成功率: {successful['overall_success_rate']:.1%}")
        
        best_patterns = successful['best_patterns']['success_rate']
        report.append(f"  最高成功率パターン:")
        for pattern, rate in list(best_patterns.items())[:3]:
            count = successful['best_patterns']['total_count'][pattern]
            report.append(f"    {pattern}: {rate:.1%} ({count}回)")
        
        # 特徴的なパターンの洞察
        report.append(f"\n💡 主要な洞察:")
        
        # ドミナント型パターンの分析
        dominant_patterns = [p for p in frequency_analysis['pattern_distribution'].keys() if 'dominant' in p]
        if dominant_patterns:
            dominant_count = sum(frequency_analysis['pattern_distribution'][p] for p in dominant_patterns)
            dominant_rate = dominant_count / frequency_analysis['total_windows'] * 100
            report.append(f"  1. 大きな動きが支配的なパターン: {dominant_rate:.1f}%")
        
        # 頻繁な小刻み動きパターンの分析
        frequent_patterns = [p for p in frequency_analysis['pattern_distribution'].keys() if 'frequent' in p]
        if frequent_patterns:
            frequent_count = sum(frequency_analysis['pattern_distribution'][p] for p in frequent_patterns)
            frequent_rate = frequent_count / frequency_analysis['total_windows'] * 100
            report.append(f"  2. 頻繁な小刻み動きパターン: {frequent_rate:.1f}%")
        
        # 方向性効率の分析
        avg_efficiency = pattern_df['directional_efficiency'].mean()
        report.append(f"  3. 平均方向性効率: {avg_efficiency:.3f}")
        if avg_efficiency > 0.8:
            report.append(f"     → 価格変動が効率的（無駄な動きが少ない）")
        elif avg_efficiency < 0.5:
            report.append(f"     → 価格変動が非効率的（往復の動きが多い）")
        
        # トレーディングへの示唆
        report.append(f"\n📈 トレーディングへの示唆:")
        
        # 最も予測しやすいパターン
        high_success_patterns = [p for p, r in best_patterns.items() if r > 0.7]
        if high_success_patterns:
            report.append(f"  • 高精度予測可能パターン: {', '.join(high_success_patterns[:2])}")
        
        # ボラティリティに関する洞察
        avg_dominance = pattern_df['major_move_dominance'].mean()
        if avg_dominance > 0.6:
            report.append(f"  • 少数の大きな動きがトレンドを決定（スキャルピング注意）")
        else:
            report.append(f"  • 多くの小さな動きが累積してトレンド形成（レンジ取引向き）")
        
        report.append("\n" + "="*60)
        
        return "\n".join(report)