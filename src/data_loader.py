"""
Tickデータ読み込みモジュール
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, List, Optional
import logging

from config import DATA_PATHS, SUPPORTED_FORMATS

class TickDataLoader:
    """Tickデータを読み込み、前処理を行うクラス"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        
    def load_data(self, 
                  file_path: Union[str, Path],
                  columns_mapping: Optional[dict] = None) -> pd.DataFrame:
        """
        Tickデータファイルを読み込む
        
        Args:
            file_path: データファイルのパス
            columns_mapping: カラム名のマッピング辞書
                例: {'time': 'timestamp', 'close': 'price'}
        
        Returns:
            pd.DataFrame: 読み込んだTickデータ
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"ファイルが見つかりません: {file_path}")
        
        if file_path.suffix not in SUPPORTED_FORMATS:
            raise ValueError(f"サポートされていないファイル形式: {file_path.suffix}")
        
        self.logger.info(f"データファイルを読み込み中: {file_path}")
        
        # ファイル形式に応じて読み込み
        if file_path.suffix == '.csv':
            df = pd.read_csv(file_path)
        elif file_path.suffix == '.json':
            df = pd.read_json(file_path)
        elif file_path.suffix == '.parquet':
            df = pd.read_parquet(file_path)
        elif file_path.suffix == '.xlsx':
            df = pd.read_excel(file_path)
        
        # カラム名のマッピング適用
        if columns_mapping:
            df = df.rename(columns=columns_mapping)
        
        # 基本的な前処理
        df = self._preprocess_data(df)
        
        self.logger.info(f"データ読み込み完了: {len(df)}行")
        return df
    
    def _preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        基本的なデータ前処理
        
        Args:
            df: 生データ
            
        Returns:
            pd.DataFrame: 前処理済みデータ
        """
        df = df.copy()
        
        # 必要カラムの確認
        required_columns = ['timestamp', 'price']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"必要なカラムが不足しています: {missing_columns}")
        
        # タイムスタンプをdatetime型に変換
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # 価格を数値型に変換
        df['price'] = pd.to_numeric(df['price'], errors='coerce')
        
        # 欠損値の処理
        df = df.dropna(subset=['timestamp', 'price'])
        
        # 時系列でソート
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # 重複行の削除
        df = df.drop_duplicates(subset=['timestamp'])
        
        return df
    
    def load_multiple_files(self, 
                           file_patterns: List[str],
                           data_directory: Optional[Path] = None) -> pd.DataFrame:
        """
        複数のTickデータファイルを読み込んで結合する
        
        Args:
            file_patterns: ファイルパターンのリスト
            data_directory: データディレクトリ（指定しない場合はconfig.DATA_PATHS['raw']）
        
        Returns:
            pd.DataFrame: 結合されたTickデータ
        """
        if data_directory is None:
            data_directory = DATA_PATHS['raw']
        
        all_data = []
        
        for pattern in file_patterns:
            files = list(data_directory.glob(pattern))
            self.logger.info(f"パターン '{pattern}' で {len(files)} ファイル発見")
            
            for file_path in files:
                try:
                    df = self.load_data(file_path)
                    df['source_file'] = file_path.name
                    all_data.append(df)
                except Exception as e:
                    self.logger.error(f"ファイル読み込みエラー {file_path}: {e}")
        
        if not all_data:
            raise ValueError("読み込み可能なデータファイルが見つかりません")
        
        # 全データを結合
        combined_df = pd.concat(all_data, ignore_index=True)
        combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)
        
        self.logger.info(f"合計 {len(combined_df)} 行のデータを結合しました")
        return combined_df
    
    def save_processed_data(self, df: pd.DataFrame, filename: str) -> None:
        """
        前処理済みデータを保存する
        
        Args:
            df: 保存するデータ
            filename: ファイル名
        """
        output_path = DATA_PATHS['processed'] / filename
        
        if filename.endswith('.csv'):
            df.to_csv(output_path, index=False)
        elif filename.endswith('.parquet'):
            df.to_parquet(output_path, index=False)
        elif filename.endswith('.xlsx'):
            df.to_excel(output_path, index=False)
        else:
            raise ValueError(f"サポートされていない保存形式: {filename}")
        
        self.logger.info(f"処理済みデータを保存しました: {output_path}")
    
    def get_data_info(self, df: pd.DataFrame) -> dict:
        """
        データの基本情報を取得する
        
        Args:
            df: 分析対象データ
        
        Returns:
            dict: データ情報
        """
        info = {
            'row_count': len(df),
            'time_range': {
                'start': df['timestamp'].min(),
                'end': df['timestamp'].max(),
                'duration': df['timestamp'].max() - df['timestamp'].min()
            },
            'price_range': {
                'min': df['price'].min(),
                'max': df['price'].max(),
                'mean': df['price'].mean(),
                'std': df['price'].std()
            },
            'tick_frequency': len(df) / (
                (df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 3600
            ),  # ticks per hour
            'columns': list(df.columns)
        }
        
        return info