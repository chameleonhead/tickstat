"""
大量ティックデータ包括分析スクリプト - 1年以上のデータを効率的に処理
"""
import sys
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import json
from typing import List, Dict, Tuple, Optional
import gc
from tqdm import tqdm

# プロジェクトのルートをパスに追加
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from config import DATA_PATHS, ensure_directories
from src.tick_pattern_analyzer import TickPatternAnalyzer

class MassiveTickDataAnalyzer:
    """大量ティックデータを効率的に分析するクラス"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.pip_size = 0.01
        self.pattern_analyzer = TickPatternAnalyzer(pip_size=self.pip_size, logger=self.logger)
        
        # メモリ効率化のための設定
        self.chunk_size = 100000  # 一度に処理するティック数
        self.batch_size = 5       # 一度に処理するファイル数
        
    def get_all_data_files(self) -> List[Path]:
        """
        すべてのティックデータファイルを取得（時系列順にソート）
        
        Returns:
            List[Path]: ソートされたファイルパスリスト
        """
        raw_files = list(DATA_PATHS['raw'].glob('ticks_USDJPY-oj5k_*.csv'))
        # ファイル名でソート（年月順になる）
        raw_files.sort()
        
        self.logger.info(f"発見されたデータファイル: {len(raw_files)}個")
        for file in raw_files:
            self.logger.info(f"  - {file.name}")
        
        return raw_files
    
    def estimate_data_size(self, files: List[Path]) -> Dict:
        """
        データサイズを推定
        
        Args:
            files: データファイルリスト
            
        Returns:
            Dict: サイズ推定結果
        """
        total_size_mb = sum(file.stat().st_size for file in files) / (1024 * 1024)
        
        # 最初のファイルで行数を推定
        sample_file = files[0]
        try:
            sample_df = pd.read_csv(sample_file, sep='\t', nrows=1000)
            sample_size_mb = sample_file.stat().st_size / (1024 * 1024)
            estimated_rows_per_mb = 1000 / sample_size_mb
            total_estimated_rows = int(total_size_mb * estimated_rows_per_mb)
        except Exception as e:
            self.logger.warning(f"サイズ推定でエラー: {e}")
            total_estimated_rows = None
        
        return {
            'total_files': len(files),
            'total_size_mb': total_size_mb,
            'estimated_total_rows': total_estimated_rows,
            'sample_file': sample_file.name
        }
    
    def load_and_preprocess_file(self, file_path: Path, 
                                date_filter: Optional[Tuple[str, str]] = None) -> Optional[pd.DataFrame]:
        """
        単一ファイルを読み込み、前処理
        
        Args:
            file_path: ファイルパス
            date_filter: (start_date, end_date) のタプル（YYYY-MM-DD形式）
            
        Returns:
            pd.DataFrame or None: 前処理済みデータ
        """
        try:
            # カラムマッピング
            columns_mapping = {
                '<DATE>': 'date',
                '<TIME>': 'time', 
                '<BID>': 'bid',
                '<ASK>': 'ask',
                '<LAST>': 'last',
                '<VOLUME>': 'volume'
            }
            
            # ファイル読み込み
            df = pd.read_csv(file_path, sep='\t')
            df = df.rename(columns=columns_mapping)
            
            # タイムスタンプと価格を作成
            df['timestamp'] = pd.to_datetime(df['date'] + ' ' + df['time'])
            df['price'] = (df['bid'] + df['ask']) / 2
            
            # 日付フィルタリング
            if date_filter:
                start_date, end_date = date_filter
                mask = (df['timestamp'].dt.date >= pd.to_datetime(start_date).date()) & \
                       (df['timestamp'].dt.date <= pd.to_datetime(end_date).date())
                df = df[mask]
            
            # 必要な列のみ選択
            tick_data = df[['timestamp', 'price', 'bid', 'ask']].copy()
            tick_data = tick_data.dropna()
            
            # メモリ最適化
            tick_data['price'] = tick_data['price'].astype('float32')
            tick_data['bid'] = tick_data['bid'].astype('float32')
            tick_data['ask'] = tick_data['ask'].astype('float32')
            
            return tick_data
            
        except Exception as e:
            self.logger.error(f"ファイル読み込みエラー {file_path.name}: {e}")
            return None
    
    def analyze_file_batch(self, files: List[Path], 
                          window_configs: List[Tuple[int, str]],
                          date_filter: Optional[Tuple[str, str]] = None) -> Dict:
        """
        複数ファイルをバッチ処理で分析
        
        Args:
            files: ファイルリスト
            window_configs: [(window_size, window_type), ...] の設定リスト
            date_filter: 日付フィルター
            
        Returns:
            Dict: バッチ分析結果
        """
        batch_results = {
            'files_processed': [],
            'total_ticks': 0,
            'pattern_results': {f"{size}_{type}": [] for size, type in window_configs},
            'monthly_stats': {},
            'errors': []
        }
        
        for file_path in tqdm(files, desc="ファイル処理中"):
            try:
                # ファイル読み込み
                tick_data = self.load_and_preprocess_file(file_path, date_filter)
                
                if tick_data is None or len(tick_data) == 0:
                    self.logger.warning(f"スキップ: {file_path.name} (データなし)")
                    continue
                
                self.logger.info(f"処理中: {file_path.name} ({len(tick_data):,}ティック)")
                
                # ティック変動計算
                tick_movements = self.pattern_analyzer.calculate_tick_movements(tick_data)
                
                # 月次統計
                month_key = file_path.stem.split('_')[-1]  # 2024-01 のような形式
                batch_results['monthly_stats'][month_key] = {
                    'tick_count': len(tick_movements),
                    'price_range': {
                        'min': float(tick_data['price'].min()),
                        'max': float(tick_data['price'].max()),
                        'range': float(tick_data['price'].max() - tick_data['price'].min())
                    },
                    'movement_stats': {
                        'up_moves': len(tick_movements[tick_movements['movement_direction'] == 'up']),
                        'down_moves': len(tick_movements[tick_movements['movement_direction'] == 'down']),
                        'avg_move_size_pips': float(tick_movements['movement_magnitude_pips'].mean()),
                        'max_move_size_pips': float(tick_movements['movement_magnitude_pips'].max())
                    }
                }
                
                # 各時間窓設定でパターン分析
                for window_size, window_type in window_configs:
                    try:
                        pattern_results = self.pattern_analyzer.analyze_time_window_patterns(
                            tick_movements, window_size, window_type
                        )
                        
                        if len(pattern_results) > 0:
                            # ファイル情報を追加
                            pattern_results['source_file'] = file_path.name
                            pattern_results['source_month'] = month_key
                            
                            # バッチ結果に追加
                            key = f"{window_size}_{window_type}"
                            batch_results['pattern_results'][key].append(pattern_results)
                        
                    except Exception as e:
                        error_msg = f"パターン分析エラー {file_path.name} ({window_size}_{window_type}): {e}"
                        self.logger.error(error_msg)
                        batch_results['errors'].append(error_msg)
                
                batch_results['files_processed'].append(file_path.name)
                batch_results['total_ticks'] += len(tick_movements)
                
                # メモリ解放
                del tick_data, tick_movements
                gc.collect()
                
            except Exception as e:
                error_msg = f"ファイル処理エラー {file_path.name}: {e}"
                self.logger.error(error_msg)
                batch_results['errors'].append(error_msg)
        
        return batch_results
    
    def consolidate_pattern_results(self, batch_results: List[Dict], 
                                  window_configs: List[Tuple[int, str]]) -> Dict:
        """
        バッチ結果を統合
        
        Args:
            batch_results: バッチ処理結果のリスト
            window_configs: 窓設定
            
        Returns:
            Dict: 統合結果
        """
        consolidated = {
            'summary': {
                'total_files': 0,
                'total_ticks': 0,
                'processing_errors': []
            },
            'monthly_stats': {},
            'pattern_analysis': {},
            'global_insights': {}
        }
        
        # 基本統計を統合
        for batch in batch_results:
            consolidated['summary']['total_files'] += len(batch['files_processed'])
            consolidated['summary']['total_ticks'] += batch['total_ticks']
            consolidated['summary']['processing_errors'].extend(batch['errors'])
            consolidated['monthly_stats'].update(batch['monthly_stats'])
        
        # パターン分析結果を統合
        for window_size, window_type in window_configs:
            key = f"{window_size}_{window_type}"
            all_patterns = []
            
            for batch in batch_results:
                if key in batch['pattern_results']:
                    for pattern_df in batch['pattern_results'][key]:
                        all_patterns.append(pattern_df)
            
            if all_patterns:
                # 全パターンデータを結合
                combined_patterns = pd.concat(all_patterns, ignore_index=True)
                
                # 頻度分析
                frequency_analysis = self.pattern_analyzer.analyze_pattern_frequency(combined_patterns)
                
                # 月次トレンド分析
                monthly_trends = self._analyze_monthly_trends(combined_patterns)
                
                consolidated['pattern_analysis'][key] = {
                    'total_windows': len(combined_patterns),
                    'frequency_analysis': frequency_analysis,
                    'monthly_trends': monthly_trends,
                    'combined_data': combined_patterns  # 詳細データ保存用
                }
        
        # グローバル洞察を生成
        consolidated['global_insights'] = self._generate_global_insights(consolidated)
        
        return consolidated
    
    def _analyze_monthly_trends(self, pattern_df: pd.DataFrame) -> Dict:
        """
        月次トレンド分析
        
        Args:
            pattern_df: パターン分析結果
            
        Returns:
            Dict: 月次トレンド
        """
        if 'source_month' not in pattern_df.columns:
            return {}
        
        monthly_analysis = {}
        
        for month in pattern_df['source_month'].unique():
            month_data = pattern_df[pattern_df['source_month'] == month]
            
            monthly_analysis[month] = {
                'window_count': len(month_data),
                'pattern_distribution': month_data['pattern_type'].value_counts().to_dict(),
                'avg_success_rate': (
                    (month_data['net_movement_magnitude_pips'] > 0) & 
                    (month_data['total_price_change_pips'] > 0) |
                    (month_data['net_movement_magnitude_pips'] < 0) & 
                    (month_data['total_price_change_pips'] < 0)
                ).mean(),
                'avg_dominance': month_data['major_move_dominance'].mean(),
                'avg_efficiency': month_data['directional_efficiency'].mean()
            }
        
        return monthly_analysis
    
    def _generate_global_insights(self, consolidated: Dict) -> Dict:
        """
        グローバル洞察を生成
        
        Args:
            consolidated: 統合結果
            
        Returns:
            Dict: グローバル洞察
        """
        insights = {
            'data_coverage': {
                'months_analyzed': len(consolidated['monthly_stats']),
                'total_ticks': consolidated['summary']['total_ticks'],
                'avg_ticks_per_month': consolidated['summary']['total_ticks'] / max(1, len(consolidated['monthly_stats']))
            },
            'seasonal_patterns': {},
            'best_performing_periods': {},
            'recommendations': []
        }
        
        # 季節性分析
        monthly_stats = consolidated['monthly_stats']
        if monthly_stats:
            volatility_by_month = {}
            movement_intensity_by_month = {}
            
            for month, stats in monthly_stats.items():
                if 'movement_stats' in stats:
                    volatility_by_month[month] = stats['price_range']['range']
                    total_moves = stats['movement_stats']['up_moves'] + stats['movement_stats']['down_moves']
                    movement_intensity_by_month[month] = total_moves / max(1, stats['tick_count'])
            
            if volatility_by_month:
                insights['seasonal_patterns'] = {
                    'highest_volatility_month': max(volatility_by_month, key=volatility_by_month.get),
                    'lowest_volatility_month': min(volatility_by_month, key=volatility_by_month.get),
                    'avg_monthly_range': np.mean(list(volatility_by_month.values())),
                    'volatility_trend': volatility_by_month
                }
        
        # 推奨事項生成
        insights['recommendations'] = [
            f"総計{consolidated['summary']['total_ticks']:,}ティックの大規模分析完了",
            f"{insights['data_coverage']['months_analyzed']}ヶ月分のデータからパターンを特定",
            "月次トレンド分析により季節性パターンを考慮したEA開発が可能",
            "大量データによる統計的信頼性の高いパターン検出を実現"
        ]
        
        return insights
    
    def run_comprehensive_analysis(self, 
                                 date_filter: Optional[Tuple[str, str]] = None,
                                 window_configs: Optional[List[Tuple[int, str]]] = None,
                                 save_detailed_results: bool = True) -> Dict:
        """
        包括的分析を実行
        
        Args:
            date_filter: 日付フィルター (start_date, end_date)
            window_configs: 窓設定リスト
            save_detailed_results: 詳細結果の保存フラグ
            
        Returns:
            Dict: 包括分析結果
        """
        if window_configs is None:
            window_configs = [
                (60, 'seconds'),    # 1分窓
                (300, 'seconds'),   # 5分窓
                (1800, 'seconds'),  # 30分窓
                (50, 'ticks'),      # 50ティック窓
                (100, 'ticks'),     # 100ティック窓
                (200, 'ticks')      # 200ティック窓
            ]
        
        self.logger.info("=" * 60)
        self.logger.info("大量ティックデータ包括分析を開始")
        self.logger.info("=" * 60)
        
        # 1. データファイル取得とサイズ推定
        files = self.get_all_data_files()
        if not files:
            raise ValueError("分析対象のデータファイルが見つかりません")
        
        size_info = self.estimate_data_size(files)
        self.logger.info(f"データ概要:")
        self.logger.info(f"  ファイル数: {size_info['total_files']}")
        self.logger.info(f"  総サイズ: {size_info['total_size_mb']:.1f} MB")
        if size_info['estimated_total_rows']:
            self.logger.info(f"  推定ティック数: {size_info['estimated_total_rows']:,}")
        
        # 2. バッチ処理
        batch_results = []
        
        # ファイルをバッチに分割
        for i in range(0, len(files), self.batch_size):
            batch_files = files[i:i + self.batch_size]
            batch_num = i // self.batch_size + 1
            total_batches = (len(files) + self.batch_size - 1) // self.batch_size
            
            self.logger.info(f"\nバッチ {batch_num}/{total_batches} 処理開始 ({len(batch_files)}ファイル)")
            
            batch_result = self.analyze_file_batch(batch_files, window_configs, date_filter)
            batch_results.append(batch_result)
            
            self.logger.info(f"バッチ {batch_num} 完了: {batch_result['total_ticks']:,}ティック処理")
        
        # 3. 結果統合
        self.logger.info("\n結果統合中...")
        consolidated_results = self.consolidate_pattern_results(batch_results, window_configs)
        
        # 4. 結果保存
        if save_detailed_results:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._save_comprehensive_results(consolidated_results, timestamp)
        
        # 5. サマリー表示
        self._display_comprehensive_summary(consolidated_results)
        
        return consolidated_results
    
    def _save_comprehensive_results(self, results: Dict, timestamp: str):
        """包括分析結果を保存"""
        
        # メイン結果JSON
        main_results = {
            'summary': results['summary'],
            'monthly_stats': results['monthly_stats'],
            'global_insights': results['global_insights'],
            'pattern_summaries': {}
        }
        
        # パターン分析の要約のみ保存（detailed dataは除く）
        for window_key, analysis in results['pattern_analysis'].items():
            main_results['pattern_summaries'][window_key] = {
                'total_windows': analysis['total_windows'],
                'frequency_analysis': analysis['frequency_analysis'],
                'monthly_trends': analysis['monthly_trends']
            }
        
        # メイン結果保存
        main_path = DATA_PATHS['output'] / f'comprehensive_analysis_{timestamp}.json'
        with open(main_path, 'w', encoding='utf-8') as f:
            json.dump(main_results, f, indent=2, ensure_ascii=False, default=str)
        
        self.logger.info(f"包括分析結果を保存: {main_path}")
        
        # 詳細データ（CSV）を保存
        for window_key, analysis in results['pattern_analysis'].items():
            if 'combined_data' in analysis:
                csv_path = DATA_PATHS['output'] / f'detailed_patterns_{window_key}_{timestamp}.csv'
                analysis['combined_data'].to_csv(csv_path, index=False, encoding='utf-8')
                self.logger.info(f"詳細パターンデータを保存: {csv_path}")
    
    def _display_comprehensive_summary(self, results: Dict):
        """包括分析サマリーを表示"""
        
        print("\n" + "=" * 80)
        print("🎯 大量ティックデータ包括分析結果")
        print("=" * 80)
        
        # 基本統計
        summary = results['summary']
        insights = results['global_insights']
        
        print(f"\n📊 データ概要:")
        print(f"  処理ファイル数: {summary['total_files']}")
        print(f"  総ティック数: {summary['total_ticks']:,}")
        print(f"  分析期間: {insights['data_coverage']['months_analyzed']}ヶ月")
        print(f"  月平均ティック数: {insights['data_coverage']['avg_ticks_per_month']:,.0f}")
        
        # エラー報告
        if summary['processing_errors']:
            print(f"  ⚠️ 処理エラー: {len(summary['processing_errors'])}件")
        
        # 季節性パターン
        if 'seasonal_patterns' in insights and insights['seasonal_patterns']:
            seasonal = insights['seasonal_patterns']
            print(f"\n🌸 季節性分析:")
            print(f"  最高ボラティリティ: {seasonal.get('highest_volatility_month', 'N/A')}")
            print(f"  最低ボラティリティ: {seasonal.get('lowest_volatility_month', 'N/A')}")
            print(f"  月平均レンジ: {seasonal.get('avg_monthly_range', 0):.4f}")
        
        # パターン分析結果
        print(f"\n🎯 パターン分析結果:")
        for window_key, analysis in results['pattern_analysis'].items():
            if analysis['total_windows'] > 0:
                freq_analysis = analysis['frequency_analysis']
                success_rate = freq_analysis['successful_patterns']['overall_success_rate']
                
                print(f"  {window_key}:")
                print(f"    分析窓数: {analysis['total_windows']:,}")
                print(f"    成功率: {success_rate:.1%}")
                
                # トップパターン
                if freq_analysis['pattern_distribution']:
                    top_pattern = max(freq_analysis['pattern_distribution'], 
                                    key=freq_analysis['pattern_distribution'].get)
                    top_count = freq_analysis['pattern_distribution'][top_pattern]
                    top_percent = freq_analysis['pattern_percentages'][top_pattern]
                    print(f"    主要パターン: {top_pattern} ({top_count}回, {top_percent:.1f}%)")
        
        # 推奨事項
        print(f"\n💡 主要な洞察:")
        for i, rec in enumerate(insights['recommendations'], 1):
            print(f"  {i}. {rec}")
        
        print("\n" + "=" * 80)

def setup_logging():
    """ログ設定のセットアップ"""
    ensure_directories()
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(DATA_PATHS['logs'] / 'comprehensive_analysis.log', encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return logging.getLogger(__name__)

def main():
    """メイン実行関数"""
    logger = setup_logging()
    
    try:
        # 大量データアナライザーを初期化
        analyzer = MassiveTickDataAnalyzer(logger)
        
        # 分析設定
        window_configs = [
            (60, 'seconds'),     # 1分窓
            (300, 'seconds'),    # 5分窓
            (1800, 'seconds'),   # 30分窓
            (50, 'ticks'),       # 50ティック窓
            (100, 'ticks'),      # 100ティック窓
        ]
        
        # 日付フィルター（必要に応じて設定）
        # date_filter = ('2024-01-01', '2024-12-31')  # 2024年のみ
        date_filter = None  # 全期間
        
        # 包括分析実行
        results = analyzer.run_comprehensive_analysis(
            date_filter=date_filter,
            window_configs=window_configs,
            save_detailed_results=True
        )
        
        logger.info("包括分析が正常に完了しました！")
        
        # 特別パターンの抽出（ユーザーが求めている逆転現象）
        extract_reversal_patterns_from_comprehensive(results, logger)
        
    except Exception as e:
        logger.error(f"包括分析中にエラーが発生しました: {e}", exc_info=True)
        raise

def extract_reversal_patterns_from_comprehensive(results: Dict, logger: logging.Logger):
    """
    包括分析結果から逆転パターンを抽出
    """
    print(f"\n{'='*80}")
    print("🔍 大規模データからの逆転パターン抽出")
    print("="*80)
    
    total_reversals = 0
    
    for window_key, analysis in results['pattern_analysis'].items():
        if 'combined_data' not in analysis or len(analysis['combined_data']) == 0:
            continue
        
        pattern_df = analysis['combined_data']
        
        # 逆転パターンを抽出
        uptrend_reversals = pattern_df[
            (pattern_df['total_price_change_pips'] > 1) &
            (pattern_df['down_count'] > pattern_df['up_count']) &
            (pattern_df['up_total_magnitude_pips'] > pattern_df['down_total_magnitude_pips'])
        ]
        
        downtrend_reversals = pattern_df[
            (pattern_df['total_price_change_pips'] < -1) &
            (pattern_df['up_count'] > pattern_df['down_count']) &
            (pattern_df['down_total_magnitude_pips'] > pattern_df['up_total_magnitude_pips'])
        ]
        
        if len(uptrend_reversals) > 0 or len(downtrend_reversals) > 0:
            print(f"\n📊 {window_key} 窓 (総計{len(pattern_df):,}窓):")
            
            if len(uptrend_reversals) > 0:
                print(f"  📈 上昇逆転: {len(uptrend_reversals):,}件 ({len(uptrend_reversals)/len(pattern_df)*100:.1f}%)")
                # 統計
                avg_down_count = uptrend_reversals['down_count'].mean()
                avg_up_count = uptrend_reversals['up_count'].mean()
                avg_result = uptrend_reversals['total_price_change_pips'].mean()
                print(f"      平均: 下降{avg_down_count:.1f}回 vs 上昇{avg_up_count:.1f}回 → +{avg_result:.2f}pips")
            
            if len(downtrend_reversals) > 0:
                print(f"  📉 下降逆転: {len(downtrend_reversals):,}件 ({len(downtrend_reversals)/len(pattern_df)*100:.1f}%)")
                # 統計
                avg_up_count = downtrend_reversals['up_count'].mean()
                avg_down_count = downtrend_reversals['down_count'].mean()
                avg_result = downtrend_reversals['total_price_change_pips'].mean()
                print(f"      平均: 上昇{avg_up_count:.1f}回 vs 下降{avg_down_count:.1f}回 → {avg_result:.2f}pips")
            
            total_reversals += len(uptrend_reversals) + len(downtrend_reversals)
    
    print(f"\n🎯 逆転パターン総計: {total_reversals:,}件")
    print(f"💡 これらのパターンを活用することで、ティック数に惑わされない")
    print(f"   より精密なトレーディングロジックの構築が可能です。")

if __name__ == "__main__":
    main()