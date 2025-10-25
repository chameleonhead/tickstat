"""
設定ファイル - Tickデータ分析プロジェクト
"""
import os
from pathlib import Path

# プロジェクトルートディレクトリ
PROJECT_ROOT = Path(__file__).parent

# データパス
DATA_PATHS = {
    'raw': PROJECT_ROOT / 'data' / 'raw',
    'processed': PROJECT_ROOT / 'data' / 'processed',
    'output': PROJECT_ROOT / 'data' / 'output',
    'logs': PROJECT_ROOT / 'logs'
}

# 分析パラメータ
ANALYSIS_CONFIG = {
    'TARGET_PIPS': 10,  # 目標pip数（10pipsに設定）
    'PIP_SIZE': 0.01,  # 1pipのサイズ（USD/JPYの場合は0.01）
    'TIMEFRAMES': ['1T', '5T', '15T', '1H'],  # 分析時間枠
    'MIN_TICK_COUNT': 10,  # 最小Tick数
    'MAX_ANALYSIS_PERIOD': 3600  # 最大分析期間（秒）
}

# 予測モデル設定
PREDICTION_CONFIG = {
    'TEST_SIZE': 0.2,  # テストデータの割合
    'CV_FOLDS': 5,  # クロスバリデーションのフォールド数
    'FEATURE_SELECTION_K': 50,  # 選択する特徴量数
    'RANDOM_STATE': 42,  # 再現性のためのシード値
    'N_JOBS': -1  # 並列処理数
}

# EA開発設定
EA_CONFIG = {
    'VOLATILITY_THRESHOLD': 2.0,  # ボラティリティスパイクの閾値
    'REGIME_WINDOW': 50,  # レジーム変化検出のウィンドウ
    'SIGNAL_THRESHOLD': 2,  # シグナル強度の閾値
    'FORWARD_PERIODS': 10,  # シグナル評価の先行期間
    'OPTIMIZATION_PARAMS': {
        'hold_periods': [3, 5, 10, 15, 20],
        'volatility_threshold': [1.0, 1.5, 2.0, 2.5, 3.0],
        'signal_threshold': [1, 2, 3, 4]
    }
}

# 実行制御設定
EXECUTION_CONFIG = {
    'RESUME_FROM_SAVED': True,  # 保存されたデータから再開するか
    'SKIP_BASIC_ANALYSIS': False,  # 基本分析をスキップするか
    'FORCE_RECOMPUTE': False,  # 強制的に再計算するか
    'AUTO_SAVE_INTERVAL': 1000,  # 自動保存間隔（処理件数）
    'CHECKPOINT_ENABLED': True  # チェックポイント機能を有効にするか
}

# ラベル付け設定
LABELING_CONFIG = {
    'FAST_THRESHOLD': 0.3,  # Fast分類の閾値（分位数）
    'SLOW_THRESHOLD': 0.7,  # Slow分類の閾値（分位数）
    'TIMEOUT_SECONDS': 1800  # タイムアウト時間（秒）
}

# 可視化設定
VISUALIZATION_CONFIG = {
    'FIGURE_SIZE': (12, 8),
    'DPI': 300,
    'STYLE': 'seaborn-v0_8',
    'COLOR_PALETTE': 'husl'
}

# データファイル形式
SUPPORTED_FORMATS = ['.csv', '.json', '.parquet', '.xlsx']

# ログ設定
LOG_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': PROJECT_ROOT / 'logs' / 'tickstat.log'
}

# 並列処理設定
PARALLEL_CONFIG = {
    'n_jobs': -1,  # CPU使用数（-1で全CPU使用）
    'chunk_size': 1000  # データ処理チャンクサイズ
}

def ensure_directories():
    """必要なディレクトリが存在することを確認"""
    for path in DATA_PATHS.values():
        path.mkdir(parents=True, exist_ok=True)
    
    # ログディレクトリも作成（既にDATA_PATHSに含まれているが念のため）
    LOG_CONFIG['file'].parent.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    ensure_directories()
    print("設定ディレクトリを作成しました。")