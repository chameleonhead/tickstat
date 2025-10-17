"""
データ管理モジュール - 分析結果の保存と読み込み
"""
import pandas as pd
import numpy as np
import json
import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple, Any, List
import logging
from datetime import datetime
import glob

class DataManager:
    """
    分析結果の保存と読み込みを管理するクラス
    """
    
    def __init__(self, data_paths: Dict[str, Path], logger: Optional[logging.Logger] = None):
        self.data_paths = data_paths
        self.logger = logger or logging.getLogger(__name__)
        
    def find_latest_analysis_data(self) -> Optional[Tuple[Path, datetime]]:
        """
        最新の分析データファイルを検索
        
        Returns:
            最新ファイルのパスとタイムスタンプ
        """
        pattern = str(self.data_paths['processed'] / 'analyzed_data_*.csv')
        files = glob.glob(pattern)
        
        if not files:
            return None
        
        # ファイル名からタイムスタンプを抽出してソート
        file_times = []
        for file_path in files:
            try:
                filename = Path(file_path).stem
                timestamp_str = filename.split('_')[-2] + '_' + filename.split('_')[-1]
                timestamp = datetime.strptime(timestamp_str, '%Y%m%d_%H%M%S')
                file_times.append((Path(file_path), timestamp))
            except:
                continue
        
        if file_times:
            # 最新のファイルを返す
            latest = max(file_times, key=lambda x: x[1])
            self.logger.info(f"最新の分析データ: {latest[0]} ({latest[1]})")
            return latest
        
        return None
    
    def load_latest_analysis_data(self) -> Optional[pd.DataFrame]:
        """
        最新の分析データを読み込み
        
        Returns:
            分析済みデータ
        """
        latest_file = self.find_latest_analysis_data()
        if latest_file is None:
            self.logger.warning("保存された分析データが見つかりません")
            return None
        
        try:
            df = pd.read_csv(latest_file[0])
            self.logger.info(f"分析データを読み込みました: {len(df)}件 ({latest_file[1]})")
            return df
        except Exception as e:
            self.logger.error(f"分析データの読み込みでエラー: {e}")
            return None
    
    def save_checkpoint(self, data: pd.DataFrame, stage: str, timestamp: str) -> Path:
        """
        チェックポイントデータを保存
        
        Args:
            data: 保存するデータ
            stage: 処理ステージ名
            timestamp: タイムスタンプ
            
        Returns:
            保存ファイルパス
        """
        checkpoint_path = self.data_paths['processed'] / f'{stage}_checkpoint_{timestamp}.csv'
        data.to_csv(checkpoint_path, index=False)
        self.logger.info(f"チェックポイント保存: {checkpoint_path}")
        return checkpoint_path
    
    def load_checkpoint(self, stage: str) -> Optional[pd.DataFrame]:
        """
        チェックポイントデータを読み込み
        
        Args:
            stage: 処理ステージ名
            
        Returns:
            チェックポイントデータ
        """
        pattern = str(self.data_paths['processed'] / f'{stage}_checkpoint_*.csv')
        files = glob.glob(pattern)
        
        if not files:
            return None
        
        # 最新のチェックポイントを取得
        latest_file = max(files, key=lambda x: Path(x).stat().st_mtime)
        
        try:
            df = pd.read_csv(latest_file)
            self.logger.info(f"{stage}チェックポイントを読み込みました: {latest_file}")
            return df
        except Exception as e:
            self.logger.error(f"チェックポイント読み込みでエラー: {e}")
            return None
    
    def save_model_state(self, models: Dict[str, Any], timestamp: str) -> Path:
        """
        モデル状態を保存
        
        Args:
            models: 保存するモデル辞書
            timestamp: タイムスタンプ
            
        Returns:
            保存ファイルパス
        """
        model_path = self.data_paths['output'] / 'models' / f'model_state_{timestamp}.pkl'
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(model_path, 'wb') as f:
            pickle.dump(models, f)
        
        self.logger.info(f"モデル状態を保存: {model_path}")
        return model_path
    
    def load_model_state(self) -> Optional[Dict[str, Any]]:
        """
        最新のモデル状態を読み込み
        
        Returns:
            モデル状態辞書
        """
        model_dir = self.data_paths['output'] / 'models'
        if not model_dir.exists():
            return None
        
        pattern = str(model_dir / 'model_state_*.pkl')
        files = glob.glob(pattern)
        
        if not files:
            return None
        
        latest_file = max(files, key=lambda x: Path(x).stat().st_mtime)
        
        try:
            with open(latest_file, 'rb') as f:
                models = pickle.load(f)
            self.logger.info(f"モデル状態を読み込みました: {latest_file}")
            return models
        except Exception as e:
            self.logger.error(f"モデル状態読み込みでエラー: {e}")
            return None
    
    def save_analysis_progress(self, progress_data: Dict[str, Any], timestamp: str) -> Path:
        """
        分析進捗を保存
        
        Args:
            progress_data: 進捗データ
            timestamp: タイムスタンプ
            
        Returns:
            保存ファイルパス
        """
        progress_path = self.data_paths['output'] / f'analysis_progress_{timestamp}.json'
        
        # numpy型をJSON対応に変換
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, datetime):
                return obj.isoformat()
            return obj
        
        with open(progress_path, 'w', encoding='utf-8') as f:
            json.dump(progress_data, f, indent=2, ensure_ascii=False, default=convert_numpy)
        
        self.logger.info(f"分析進捗を保存: {progress_path}")
        return progress_path
    
    def load_analysis_progress(self) -> Optional[Dict[str, Any]]:
        """
        最新の分析進捗を読み込み
        
        Returns:
            進捗データ
        """
        pattern = str(self.data_paths['output'] / 'analysis_progress_*.json')
        files = glob.glob(pattern)
        
        if not files:
            return None
        
        latest_file = max(files, key=lambda x: Path(x).stat().st_mtime)
        
        try:
            with open(latest_file, 'r', encoding='utf-8') as f:
                progress = json.load(f)
            self.logger.info(f"分析進捗を読み込みました: {latest_file}")
            return progress
        except Exception as e:
            self.logger.error(f"分析進捗読み込みでエラー: {e}")
            return None
    
    def get_resume_point(self) -> Dict[str, Any]:
        """
        再開ポイントの情報を取得
        
        Returns:
            再開ポイント情報
        """
        resume_info = {
            'has_analysis_data': False,
            'has_model_state': False,
            'has_progress': False,
            'latest_timestamp': None,
            'available_stages': []
        }
        
        # 分析データの確認
        latest_analysis = self.find_latest_analysis_data()
        if latest_analysis:
            resume_info['has_analysis_data'] = True
            resume_info['latest_timestamp'] = latest_analysis[1]
            resume_info['available_stages'].append('prediction_modeling')
        
        # モデル状態の確認
        model_state = self.load_model_state()
        if model_state:
            resume_info['has_model_state'] = True
            resume_info['available_stages'].append('ea_optimization')
        
        # 進捗データの確認
        progress = self.load_analysis_progress()
        if progress:
            resume_info['has_progress'] = True
            if 'completed_stages' in progress:
                resume_info['available_stages'].extend(progress['completed_stages'])
        
        return resume_info
    
    def clean_old_files(self, keep_days: int = 7):
        """
        古いファイルをクリーンアップ
        
        Args:
            keep_days: 保持日数
        """
        cutoff_time = datetime.now().timestamp() - (keep_days * 24 * 3600)
        
        # 各ディレクトリのファイルをチェック
        for path_name, path in self.data_paths.items():
            if path.exists():
                for file_path in path.rglob('*'):
                    if file_path.is_file() and file_path.stat().st_mtime < cutoff_time:
                        # 重要なファイルは保護
                        if not any(keyword in file_path.name for keyword in ['latest', 'final', 'master']):
                            try:
                                file_path.unlink()
                                self.logger.info(f"古いファイルを削除: {file_path}")
                            except Exception as e:
                                self.logger.warning(f"ファイル削除でエラー: {file_path}, {e}")


class AnalysisResumer:
    """
    分析の再開を管理するクラス
    """
    
    def __init__(self, data_manager: DataManager, logger: Optional[logging.Logger] = None):
        self.data_manager = data_manager
        self.logger = logger or logging.getLogger(__name__)
        
    def can_resume(self) -> bool:
        """
        再開可能かチェック
        
        Returns:
            再開可能かどうか
        """
        resume_info = self.data_manager.get_resume_point()
        return resume_info['has_analysis_data']
    
    def get_resume_options(self) -> Dict[str, Any]:
        """
        再開オプションを取得
        
        Returns:
            再開オプション情報
        """
        resume_info = self.data_manager.get_resume_point()
        
        options = {
            'can_resume': resume_info['has_analysis_data'],
            'resume_from_prediction': resume_info['has_analysis_data'],
            'resume_from_optimization': resume_info['has_model_state'],
            'latest_data_time': resume_info['latest_timestamp'],
            'available_stages': resume_info['available_stages']
        }
        
        return options
    
    def resume_from_analysis_data(self) -> Optional[pd.DataFrame]:
        """
        分析データから再開
        
        Returns:
            読み込んだ分析データ
        """
        self.logger.info("保存された分析データから再開します")
        return self.data_manager.load_latest_analysis_data()
    
    def resume_from_checkpoint(self, stage: str) -> Optional[pd.DataFrame]:
        """
        チェックポイントから再開
        
        Args:
            stage: 再開するステージ
            
        Returns:
            チェックポイントデータ
        """
        self.logger.info(f"{stage}チェックポイントから再開します")
        return self.data_manager.load_checkpoint(stage)
    
    def display_resume_options(self):
        """
        再開オプションを表示
        """
        options = self.get_resume_options()
        
        print("\n" + "="*50)
        print("分析再開オプション")
        print("="*50)
        
        if options['can_resume']:
            print("✅ 保存されたデータが見つかりました")
            if options['latest_data_time']:
                print(f"📅 最新データ: {options['latest_data_time']}")
            
            print("\n利用可能な再開ポイント:")
            if options['resume_from_prediction']:
                print("  1. 予測モデル開発から再開")
            if options['resume_from_optimization']:
                print("  2. EA最適化から再開")
            
            if options['available_stages']:
                print(f"\n完了済みステージ: {', '.join(options['available_stages'])}")
        else:
            print("❌ 再開可能なデータが見つかりません")
            print("新規分析を実行します")
        
        print("="*50)