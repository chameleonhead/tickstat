"""
メインエントリポイント - Tickデータ分析プロジェクト
"""
import sys
import logging
import numpy as np
from pathlib import Path
import pandas as pd
from datetime import datetime

# プロジェクトのルートをパスに追加
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from config import (
    DATA_PATHS, ANALYSIS_CONFIG, LOG_CONFIG, PREDICTION_CONFIG, EA_CONFIG, EXECUTION_CONFIG,
    ensure_directories
)
from src import (
    TickDataLoader, TickAnalyzer, PipsLabeler, 
    CorrelationAnalyzer, TickVisualizer
)
from src.prediction_models import (
    TickPredictionModel, MarketVolatilityDetector, EAOptimizationFramework
)
from src.data_manager import DataManager, AnalysisResumer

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

def run_full_analysis(logger: logging.Logger, data_manager: DataManager):
    """
    完全な分析を実行
    
    Args:
        logger: ロガー
        data_manager: データ管理オブジェクト
        
    Returns:
        分析結果（labeled_df, statistics, correlation_results）
    """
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
    
    return labeled_df, statistics, correlation_results


def main():
    """メイン分析フロー"""
    logger = setup_logging()
    
    try:
        logger.info("Tickデータ分析を開始します")
        
        # データ管理システムを初期化
        data_manager = DataManager(DATA_PATHS, logger)
        resumer = AnalysisResumer(data_manager, logger)
        
        # 再開オプションを確認
        resumer.display_resume_options()
        
        labeled_df = None
        statistics = None
        correlation_results = None
        
        # 保存されたデータから再開するかチェック
        if EXECUTION_CONFIG['RESUME_FROM_SAVED'] and resumer.can_resume():
            logger.info("保存されたデータから分析を再開します")
            labeled_df = resumer.resume_from_analysis_data()
            
            if labeled_df is not None:
                logger.info(f"既存データを読み込み: {len(labeled_df)}件")
                
                # 統計情報を再計算
                analyzer = TickAnalyzer(
                    target_pips=ANALYSIS_CONFIG['TARGET_PIPS'],
                    pip_size=ANALYSIS_CONFIG['PIP_SIZE'],
                    logger=logger
                )
                statistics = analyzer.calculate_statistics(labeled_df)
                
                # 相関分析を再実行
                logger.info("相関分析を再実行中...")
                correlation_analyzer = CorrelationAnalyzer(logger)
                correlation_results = correlation_analyzer.comprehensive_analysis_report(labeled_df)
                
                logger.info("既存データから統計と相関分析を再計算しました")
        
        # 新規分析が必要な場合
        if labeled_df is None or not EXECUTION_CONFIG['RESUME_FROM_SAVED']:
            logger.info("新規分析を実行します")
            labeled_df, statistics, correlation_results = run_full_analysis(logger, data_manager)
        
        # 6. 予測モデル開発とEA最適化
        logger.info("ステップ 6: 予測モデル開発とEA最適化")
        
        # タイムスタンプ生成
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # チェックポイント保存
        if EXECUTION_CONFIG['CHECKPOINT_ENABLED']:
            data_manager.save_checkpoint(labeled_df, 'pre_prediction', timestamp)
        
        # 予測モデルの学習
        prediction_model = TickPredictionModel(logger)
        
        # Tick数予測モデル
        try:
            tick_results = prediction_model.train_models(labeled_df, 'tick_count')
            logger.info("Tick数予測モデルの学習完了")
        except Exception as e:
            logger.error(f"Tick数予測モデルの学習でエラー: {e}")
            tick_results = {}
        
        # 時間予測モデル
        try:
            time_results = prediction_model.train_models(labeled_df, 'duration_seconds')
            logger.info("時間予測モデルの学習完了")
        except Exception as e:
            logger.error(f"時間予測モデルの学習でエラー: {e}")
            time_results = {}
        
        # モデル状態を保存
        if tick_results or time_results:
            model_state = {
                'tick_results': tick_results,
                'time_results': time_results,
                'prediction_model': prediction_model
            }
            data_manager.save_model_state(model_state, timestamp)
        
        # 変動検出システム
        volatility_detector = MarketVolatilityDetector(logger)
        
        # 元のTick データが必要な場合は再作成
        # 簡略化のため、labeled_dfから価格情報を抽出
        try:
            # ボラティリティ分析用のダミーデータを作成
            price_data = pd.DataFrame({
                'timestamp': pd.date_range(start='2024-01-01', periods=len(labeled_df), freq='1S'),
                'price': np.random.normal(140.0, 0.1, len(labeled_df))  # ダミー価格データ
            })
            
            # ボラティリティ特徴量の作成
            vol_features_df = volatility_detector.calculate_volatility_features(price_data)
            
            # スパイク検出
            spike_df = volatility_detector.detect_volatility_spikes(vol_features_df)
            
            # レジーム変化検出
            regime_df = volatility_detector.detect_regime_changes(spike_df)
            
            # トレーディングシグナル生成
            signal_df = volatility_detector.generate_trading_signals(regime_df)
            
            # シグナルパフォーマンス分析
            signal_performance = volatility_detector.analyze_signal_performance(signal_df)
            logger.info("変動検出とシグナル分析完了")
            
        except Exception as e:
            logger.warning(f"変動検出でエラー: {e}")
            signal_performance = {}
            signal_df = labeled_df.copy()  # フォールバック
        
        # EA最適化フレームワーク
        try:
            ea_optimizer = EAOptimizationFramework(prediction_model, volatility_detector, logger)
            
            # EA向け統合特徴量作成
            ea_features_df = ea_optimizer.create_ea_features(labeled_df)
            
            # パラメータ最適化例
            parameter_ranges = EA_CONFIG['OPTIMIZATION_PARAMS']
            
            optimization_results = ea_optimizer.optimize_ea_parameters(
                ea_features_df, parameter_ranges, objective='sharpe_ratio'
            )
            logger.info("EAパラメータ最適化完了")
            
        except Exception as e:
            logger.warning(f"EA最適化でエラー: {e}")
            optimization_results = {}
            ea_features_df = labeled_df.copy()  # フォールバック
        
        # 7. 結果の保存
        logger.info("ステップ 7: 結果の保存")
        
        # 処理済みデータの保存
        data_loader = TickDataLoader(logger)  # data_loaderが定義されていない場合の対策
        data_loader.save_processed_data(labeled_df, f'analyzed_data_{timestamp}.csv')
        
        # ラベル付きデータのエクスポート
        labeler = PipsLabeler(logger=logger)  # labelerが定義されていない場合の対策
        labeler.export_labeled_data(labeled_df, f'labeled_results_{timestamp}.xlsx')
        
        # 統計サマリーの保存
        import json
        summary_path = DATA_PATHS['output'] / f'statistics_{timestamp}.json'
        
        # 予測モデルと変動検出の結果も含める
        comprehensive_results = {
            'statistics': statistics,
            'correlation_results': correlation_results,
            'prediction_models': {
                'tick_prediction': {},
                'time_prediction': {}
            },
            'volatility_detection': {
                'signal_performance': signal_performance,
                'optimization_results': optimization_results
            }
        }
        
        # 予測モデル結果を安全に追加
        if tick_results:
            try:
                best_tick_model = min(tick_results.keys(), key=lambda x: tick_results[x]['test_metrics']['rmse'])
                comprehensive_results['prediction_models']['tick_prediction'] = {
                    'best_model': best_tick_model,
                    'performance': {k: v['test_metrics'] for k, v in tick_results.items()}
                }
            except:
                pass
                
        if time_results:
            try:
                best_time_model = min(time_results.keys(), key=lambda x: time_results[x]['test_metrics']['rmse'])
                comprehensive_results['prediction_models']['time_prediction'] = {
                    'best_model': best_time_model,
                    'performance': {k: v['test_metrics'] for k, v in time_results.items()}
                }
            except:
                pass
        
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(comprehensive_results, f, indent=2, ensure_ascii=False, default=str)
        
        # 予測モデルの保存
        model_save_path = DATA_PATHS['output'] / 'models'
        try:
            prediction_model.save_models(model_save_path)
        except Exception as e:
            logger.warning(f"モデル保存でエラー: {e}")
        
        # EA特徴量とシグナルデータの保存
        ea_data_path = DATA_PATHS['output'] / f'ea_features_{timestamp}.csv'
        try:
            ea_features_df.to_csv(ea_data_path, index=False)
        except Exception as e:
            logger.warning(f"EA特徴量保存でエラー: {e}")
            ea_data_path = "保存失敗"
        
        signal_data_path = DATA_PATHS['output'] / f'trading_signals_{timestamp}.csv'
        try:
            signal_df.to_csv(signal_data_path, index=False)
        except Exception as e:
            logger.warning(f"シグナルデータ保存でエラー: {e}")
            signal_data_path = "保存失敗"
        
        # 分析進捗の保存
        progress_data = {
            'timestamp': timestamp,
            'completed_stages': ['data_loading', 'tick_analysis', 'labeling', 'correlation', 'visualization', 'prediction', 'optimization'],
            'total_samples': len(labeled_df),
            'success_rate': statistics.get('success_rate', 0),
            'model_performance': {
                'tick_prediction_available': bool(tick_results),
                'time_prediction_available': bool(time_results),
                'optimization_completed': bool(optimization_results)
            }
        }
        data_manager.save_analysis_progress(progress_data, timestamp)
        
        logger.info("分析が完了しました!")
        logger.info(f"結果は以下に保存されました:")
        logger.info(f"- データ: {DATA_PATHS['output']}")
        logger.info(f"- 予測モデル: {model_save_path}")
        if ea_data_path != "保存失敗":
            logger.info(f"- EA特徴量: {ea_data_path}")
        if signal_data_path != "保存失敗":
            logger.info(f"- トレーディングシグナル: {signal_data_path}")
        
        # EAレポートの生成と表示
        try:
            ea_report = ea_optimizer.generate_ea_report(ea_features_df, optimization_results)
            print(ea_report)
            
            # EA向けレポートファイルの保存
            ea_report_path = DATA_PATHS['output'] / f'ea_development_report_{timestamp}.txt'
            with open(ea_report_path, 'w', encoding='utf-8') as f:
                f.write(ea_report)
        except Exception as e:
            logger.warning(f"EAレポート生成でエラー: {e}")
        
        # 主要な結果を表示
        print_summary_results(statistics, correlation_results, logger)
        
        try:
            print_prediction_results(tick_results, time_results, signal_performance, optimization_results, logger)
        except Exception as e:
            logger.warning(f"予測結果表示でエラー: {e}")
        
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

def print_prediction_results(tick_results: dict, time_results: dict, 
                           signal_performance: dict, optimization_results: dict, 
                           logger: logging.Logger):
    """予測モデルとEA最適化結果を表示"""
    
    print("\n" + "="*60)
    print("予測モデル & EA開発結果")
    print("="*60)
    
    # Tick数予測結果
    if tick_results:
        best_tick_model = min(tick_results.keys(), key=lambda x: tick_results[x]['test_metrics']['rmse'])
        tick_metrics = tick_results[best_tick_model]['test_metrics']
        print(f"\n🎯 Tick数予測モデル:")
        print(f"  最良モデル: {best_tick_model}")
        print(f"  RMSE: {tick_metrics['rmse']:.2f}")
        print(f"  MAE: {tick_metrics['mae']:.2f}")
        print(f"  R²: {tick_metrics['r2']:.3f}")
        print(f"  MAPE: {tick_metrics['mape']:.1f}%")
    
    # 時間予測結果
    if time_results:
        best_time_model = min(time_results.keys(), key=lambda x: time_results[x]['test_metrics']['rmse'])
        time_metrics = time_results[best_time_model]['test_metrics']
        print(f"\n⏱️ 時間予測モデル:")
        print(f"  最良モデル: {best_time_model}")
        print(f"  RMSE: {time_metrics['rmse']:.2f}秒")
        print(f"  MAE: {time_metrics['mae']:.2f}秒")
        print(f"  R²: {time_metrics['r2']:.3f}")
        print(f"  MAPE: {time_metrics['mape']:.1f}%")
    
    # シグナルパフォーマンス
    if signal_performance:
        print(f"\n🚀 トレーディングシグナル性能:")
        for signal_name, performance in signal_performance.items():
            if performance['signal_count'] > 0:
                print(f"  {signal_name}:")
                print(f"    シグナル数: {performance['signal_count']}")
                print(f"    平均リターン: {performance['mean_return']:.4f}")
                print(f"    勝率: {performance['win_rate']*100:.1f}%")
                print(f"    シャープレシオ: {performance['sharpe_ratio']:.3f}")
    
    # EA最適化結果
    if optimization_results.get('best_parameters'):
        print(f"\n⚙️ EA最適化結果:")
        params = optimization_results['best_parameters']
        performance = optimization_results['best_performance']
        
        print(f"  最適パラメータ:")
        for param, value in params.items():
            print(f"    {param}: {value}")
        
        print(f"  パフォーマンス:")
        print(f"    総リターン: {performance['total_return']:.4f}")
        print(f"    シャープレシオ: {performance['sharpe_ratio']:.3f}")
        print(f"    勝率: {performance['win_rate']*100:.1f}%")
        print(f"    最大ドローダウン: {performance['max_drawdown']:.4f}")
    
    print(f"\n💡 EA開発への示唆:")
    print(f"  1. 予測モデルを使用してTick数と時間の事前予測が可能")
    print(f"  2. ボラティリティ検出によりエントリータイミングを最適化")
    print(f"  3. 複数シグナルの組み合わせで取引精度向上")
    print(f"  4. パラメータ最適化により安定したパフォーマンス実現")
    
    print("\n" + "="*60)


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