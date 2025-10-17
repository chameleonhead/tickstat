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
    'output': PROJECT_ROOT / 'data' / 'output'
}

# 分析パラメータ
ANALYSIS_CONFIG = {
    'TARGET_PIPS': 10,  # 目標pip数（10pipsに設定）
    'PIP_SIZE': 0.01,  # 1pipのサイズ（USD/JPYの場合は0.01）
    'TIMEFRAMES': ['1T', '5T', '15T', '1H'],  # 分析時間枠
    'MIN_TICK_COUNT': 10,  # 最小Tick数
    'MAX_ANALYSIS_PERIOD': 3600  # 最大分析期間（秒）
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
    
    # ログディレクトリも作成
    LOG_CONFIG['file'].parent.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    ensure_directories()
    print("設定ディレクトリを作成しました。")