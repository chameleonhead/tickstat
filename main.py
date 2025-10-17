"""
メインエントリポイント - Tickデータ分析プロジェクト
"""
import sys
import logging
from pathlib import Path
import pandas as pd
from datetime import datetime

# プロジェクトのルートをパスに追加
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from config import (
    DATA_PATHS, ANALYSIS_CONFIG, LOG_CONFIG, 
    ensure_directories
)
from src import (
    TickDataLoader, TickAnalyzer, PipsLabeler, 
    CorrelationAnalyzer, TickVisualizer
)

def setup_logging():
    """ログ設定のセットアップ"""
    ensure_directories()
    
    logging.basicConfig(
        level=getattr(logging, LOG_CONFIG['level']),
        format=LOG_CONFIG['format'],
        handlers=[
            logging.FileHandler(LOG_CONFIG['file'], encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info("ログ設定が完了しました")
    return logger

def main():
    """メイン分析フロー"""
    logger = setup_logging()
    
    try:
        logger.info("Tickデータ分析を開始します")
        
        # 1. データ読み込み
        logger.info("ステップ 1: データ読み込み")
        data_loader = TickDataLoader(logger)
        
        # データファイルを検索
        raw_files = list(DATA_PATHS['raw'].glob('*.csv'))
        if not raw_files:
            logger.warning("data/rawフォルダにCSVファイルが見つかりません")
            logger.info("サンプルデータを生成します...")
            sample_data = generate_sample_data()
            sample_path = DATA_PATHS['raw'] / 'sample_tick_data.csv'
            sample_data.to_csv(sample_path, index=False)
            logger.info(f"サンプルデータを作成しました: {sample_path}")
            raw_files = [sample_path]
        
        # 最初のファイルを読み込み（複数ファイル対応も可能）
        # カラムマッピングを定義（実際のデータ形式に合わせて）
        columns_mapping = {
            '<DATE>': 'date',
            '<TIME>': 'time', 
            '<BID>': 'bid',
            '<ASK>': 'ask',
            '<LAST>': 'last',
            '<VOLUME>': 'volume'
        }
        
        # CSVをタブ区切りで読み込み（より多くのデータを使用）
        import pandas as pd
        df = pd.read_csv(raw_files[0], sep='\t', nrows=200000)  # 200,000行を使用（より長い期間をカバー）
        df = df.rename(columns=columns_mapping)
        
        # タイムスタンプと価格を作成
        df['timestamp'] = pd.to_datetime(df['date'] + ' ' + df['time'])
        df['price'] = (df['bid'] + df['ask']) / 2  # 中間価格を計算
        
        # 必要な列のみ選択
        tick_data = df[['timestamp', 'price', 'bid', 'ask']].copy()
        tick_data = tick_data.dropna()
        logger.info(f"データ読み込み完了: {len(tick_data)}件")
        
        # データ情報を表示
        data_info = data_loader.get_data_info(tick_data)
        logger.info(f"データ期間: {data_info['time_range']['start']} - {data_info['time_range']['end']}")
        logger.info(f"価格範囲: {data_info['price_range']['min']:.4f} - {data_info['price_range']['max']:.4f}")
        
        # 2. Tick分析
        logger.info("ステップ 2: Tick分析")
        analyzer = TickAnalyzer(
            target_pips=ANALYSIS_CONFIG['TARGET_PIPS'],
            pip_size=ANALYSIS_CONFIG['PIP_SIZE'],
            logger=logger
        )
        
        results_df = analyzer.analyze_pips_progression(tick_data)
        statistics = analyzer.calculate_statistics(results_df)
        
        logger.info(f"分析完了 - 成功率: {statistics.get('success_rate', 0)*100:.1f}%")
        
        # 3. ラベル付け
        logger.info("ステップ 3: ラベル付け")
        labeler = PipsLabeler(logger=logger)
        labeled_df = labeler.create_labels(results_df)
        labeled_df = labeler.create_performance_score(labeled_df)
        
        # 4. 相関分析
        logger.info("ステップ 4: 相関分析")
        correlation_analyzer = CorrelationAnalyzer(logger)
        correlation_results = correlation_analyzer.comprehensive_analysis_report(labeled_df)
        
        # 5. 可視化とレポート生成
        logger.info("ステップ 5: 可視化とレポート生成")
        visualizer = TickVisualizer(logger)
        report_path = visualizer.generate_summary_report(
            labeled_df, correlation_results, statistics
        )
        
        # 6. 結果の保存
        logger.info("ステップ 6: 結果の保存")
        
        # 処理済みデータの保存
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        data_loader.save_processed_data(labeled_df, f'analyzed_data_{timestamp}.csv')
        
        # ラベル付きデータのエクスポート
        labeler.export_labeled_data(labeled_df, f'labeled_results_{timestamp}.xlsx')
        
        # 統計サマリーの保存
        import json
        summary_path = DATA_PATHS['output'] / f'statistics_{timestamp}.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump({
                'statistics': statistics,
                'correlation_results': correlation_results
            }, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info("分析が完了しました!")
        logger.info(f"結果は以下に保存されました:")
        logger.info(f"- レポート: {report_path}")
        logger.info(f"- データ: {DATA_PATHS['output']}")
        
        # 主要な結果を表示
        print_summary_results(statistics, correlation_results, logger)
        
    except Exception as e:
        logger.error(f"分析中にエラーが発生しました: {e}", exc_info=True)
        raise

def generate_sample_data(n_samples: int = 1000) -> pd.DataFrame:
    """
    サンプルTickデータを生成（デモ用）
    
    Args:
        n_samples: サンプル数
        
    Returns:
        pd.DataFrame: サンプルTickデータ
    """
    import numpy as np
    
    # ベース価格とランダムウォーク
    base_price = 110.0000
    price_changes = np.random.normal(0, 0.0010, n_samples)  # 平均0、標準偏差1pip相当
    prices = base_price + np.cumsum(price_changes)
    
    # タイムスタンプ（1秒間隔）
    timestamps = pd.date_range(
        start='2024-01-01 09:00:00',
        periods=n_samples,
        freq='1S'
    )
    
    # 出来高（オプション）
    volumes = np.random.randint(1, 100, n_samples)
    
    sample_data = pd.DataFrame({
        'timestamp': timestamps,
        'price': prices,
        'volume': volumes
    })
    
    return sample_data

def print_summary_results(statistics: dict, correlation_results: dict, logger: logging.Logger):
    """主要結果のサマリーを表示"""
    
    print("\n" + "="*60)
    print("分析結果サマリー")
    print("="*60)
    
    # 基本統計
    print(f"\n📊 基本統計:")
    print(f"  総サンプル数: {statistics.get('total_samples', 0):,}")
    print(f"  目標達成数: {statistics.get('achieved_count', 0):,}")
    print(f"  成功率: {statistics.get('success_rate', 0)*100:.1f}%")
    
    tick_stats = statistics.get('tick_count_stats', {})
    if tick_stats:
        print(f"\n🎯 Tick数統計:")
        print(f"  平均: {tick_stats.get('mean', 0):.1f}")
        print(f"  中央値: {tick_stats.get('median', 0):.1f}")
        print(f"  標準偏差: {tick_stats.get('std', 0):.1f}")
        print(f"  範囲: {tick_stats.get('min', 0):.0f} - {tick_stats.get('max', 0):.0f}")
    
    time_stats = statistics.get('time_stats', {})
    if time_stats:
        print(f"\n⏱️ 時間統計:")
        print(f"  平均: {time_stats.get('mean_seconds', 0):.1f}秒")
        print(f"  中央値: {time_stats.get('median_seconds', 0):.1f}秒")
        print(f"  標準偏差: {time_stats.get('std_seconds', 0):.1f}秒")
    
    # 相関分析結果
    basic_corr = correlation_results.get('basic_correlations', {}).get('time_vs_tick', {})
    if basic_corr:
        print(f"\n🔗 相関分析:")
        print(f"  時間 vs Tick数:")
        print(f"    相関係数: {basic_corr.get('pearson_r', 0):.3f}")
        print(f"    p値: {basic_corr.get('pearson_p_value', 1):.3f}")
        print(f"    解釈: {basic_corr.get('interpretation', 'N/A')}")
    
    # 推奨事項
    summary = correlation_results.get('summary', {})
    recommendations = summary.get('recommendations', [])
    if recommendations:
        print(f"\n💡 推奨事項:")
        for i, rec in enumerate(recommendations[:3], 1):  # 最初の3つのみ表示
            print(f"  {i}. {rec}")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main()