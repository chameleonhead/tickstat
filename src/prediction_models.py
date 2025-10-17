"""
予測モデル - Tick単位のEA開発向け予測と変動検出
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from sklearn.model_selection import train_test_split, cross_val_score, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression
import joblib
import logging
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class TickPredictionModel:
    """
    Tick数と時間の予測モデル
    EA開発に必要な予測機能を提供
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.models = {}
        self.scalers = {}
        self.feature_selectors = {}
        self.feature_importance = {}
        self.model_performance = {}
        
        # 利用可能なモデル
        self.available_models = {
            'linear': LinearRegression(),
            'ridge': Ridge(alpha=1.0),
            'lasso': Lasso(alpha=1.0),
            'random_forest': RandomForestRegressor(
                n_estimators=100, 
                random_state=42,
                n_jobs=-1
            ),
            'gradient_boost': GradientBoostingRegressor(
                n_estimators=100,
                random_state=42
            )
        }
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        EA開発向けの特徴量を作成
        
        Args:
            df: 分析済みデータ
            
        Returns:
            特徴量付きデータ
        """
        features_df = df.copy()
        
        # 時間関連特徴量
        if 'timestamp' in features_df.columns:
            features_df['hour'] = pd.to_datetime(features_df['timestamp']).dt.hour
            features_df['minute'] = pd.to_datetime(features_df['timestamp']).dt.minute
            features_df['day_of_week'] = pd.to_datetime(features_df['timestamp']).dt.dayofweek
            features_df['is_weekend'] = features_df['day_of_week'].isin([5, 6]).astype(int)
            
            # 市場セッション
            features_df['is_asian_session'] = features_df['hour'].between(0, 9).astype(int)
            features_df['is_london_session'] = features_df['hour'].between(8, 17).astype(int)
            features_df['is_ny_session'] = features_df['hour'].between(13, 22).astype(int)
            features_df['is_overlap_session'] = (
                features_df['is_london_session'] & features_df['is_ny_session']
            ).astype(int)
        
        # 価格変動関連特徴量
        if 'start_price' in features_df.columns and 'end_price' in features_df.columns:
            features_df['price_change'] = features_df['end_price'] - features_df['start_price']
            features_df['price_change_abs'] = features_df['price_change'].abs()
            features_df['price_change_pct'] = (
                features_df['price_change'] / features_df['start_price'] * 100
            )
        
        # Tick数関連特徴量
        if 'tick_count' in features_df.columns:
            # 移動平均
            for window in [5, 10, 20, 50]:
                col_name = f'tick_count_ma_{window}'
                features_df[col_name] = features_df['tick_count'].rolling(
                    window=window, min_periods=1
                ).mean()
                
                # 移動平均からの乖離
                features_df[f'tick_count_deviation_{window}'] = (
                    features_df['tick_count'] - features_df[col_name]
                )
            
            # Tick数のボラティリティ
            for window in [5, 10, 20]:
                features_df[f'tick_count_volatility_{window}'] = (
                    features_df['tick_count'].rolling(window=window).std()
                )
        
        # 時間関連特徴量
        if 'duration_seconds' in features_df.columns:
            # 移動平均
            for window in [5, 10, 20]:
                col_name = f'duration_ma_{window}'
                features_df[col_name] = features_df['duration_seconds'].rolling(
                    window=window, min_periods=1
                ).mean()
                
                # 効率性指標（Tick数/時間）
                features_df[f'efficiency_{window}'] = (
                    features_df['tick_count'] / (features_df[col_name] + 1)
                )
        
        # 統計的特徴量
        if 'tick_count' in features_df.columns:
            # Z-score
            features_df['tick_count_zscore'] = (
                (features_df['tick_count'] - features_df['tick_count'].mean()) / 
                features_df['tick_count'].std()
            )
            
            # パーセンタイル
            features_df['tick_count_percentile'] = features_df['tick_count'].rank(pct=True)
        
        # 変動率特徴量
        if 'volatility' in features_df.columns:
            features_df['volatility_log'] = np.log1p(features_df['volatility'])
            
            # ボラティリティレジーム
            vol_quantiles = features_df['volatility'].quantile([0.33, 0.67])
            features_df['volatility_regime'] = 1  # 中程度
            features_df.loc[features_df['volatility'] <= vol_quantiles.iloc[0], 'volatility_regime'] = 0  # 低
            features_df.loc[features_df['volatility'] >= vol_quantiles.iloc[1], 'volatility_regime'] = 2  # 高
        
        # ラグ特徴量
        lag_columns = ['tick_count', 'duration_seconds']
        for col in lag_columns:
            if col in features_df.columns:
                for lag in [1, 2, 3, 5]:
                    features_df[f'{col}_lag_{lag}'] = features_df[col].shift(lag)
        
        # NaN値を処理（数値型のみ）
        numeric_columns = features_df.select_dtypes(include=[np.number]).columns
        features_df[numeric_columns] = features_df[numeric_columns].fillna(
            features_df[numeric_columns].median()
        )
        
        # カテゴリカル変数を数値に変換
        categorical_columns = features_df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col in features_df.columns:
                # ラベルエンコーディング
                unique_vals = features_df[col].dropna().unique()
                if len(unique_vals) > 0:
                    label_map = {val: i for i, val in enumerate(unique_vals)}
                    features_df[col] = features_df[col].map(label_map).fillna(-1)
        
        # 残りのNaN値を0で埋める
        features_df = features_df.fillna(0)
        
        self.logger.info(f"特徴量作成完了: {features_df.shape[1]}個の特徴量")
        return features_df
    
    def prepare_training_data(self, df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
        """
        学習用データを準備
        
        Args:
            df: 特徴量付きデータ
            target_col: 目的変数のカラム名
            
        Returns:
            特徴量とターゲット
        """
        # 特徴量選択（数値型のみ）
        feature_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # ターゲット列を除外
        if target_col in feature_columns:
            feature_columns.remove(target_col)
        
        # 特定の列を除外（予測に適さない列）
        exclude_columns = ['timestamp', 'start_time', 'end_time']
        feature_columns = [col for col in feature_columns if col not in exclude_columns]
        
        # 無限値やNaN値を除外
        X = df[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0)
        y = df[target_col].replace([np.inf, -np.inf], np.nan)
        
        # yのNaN値を中央値で埋める
        if y.isna().any():
            y = y.fillna(y.median())
        
        self.logger.info(f"学習データ準備完了: {X.shape[1]}個の特徴量, {len(y)}サンプル")
        return X, y
    
    def train_models(self, df: pd.DataFrame, target_col: str, test_size: float = 0.2) -> Dict[str, Any]:
        """
        複数のモデルを学習
        
        Args:
            df: 学習データ
            target_col: 目的変数
            test_size: テストデータの割合
            
        Returns:
            学習結果
        """
        self.logger.info(f"モデル学習開始: ターゲット={target_col}")
        
        # 特徴量作成
        features_df = self.create_features(df)
        X, y = self.prepare_training_data(features_df, target_col)
        
        # 時系列分割（EAの実際の使用に近い）
        tscv = TimeSeriesSplit(n_splits=5)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, shuffle=False  # 時系列順序を保持
        )
        
        # スケーリング
        scaler = RobustScaler()  # 外れ値に強い
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 特徴量選択
        selector = SelectKBest(score_func=f_regression, k=min(50, X_train.shape[1]))
        X_train_selected = selector.fit_transform(X_train_scaled, y_train)
        X_test_selected = selector.transform(X_test_scaled)
        
        # 選択された特徴量名を取得
        selected_features = X.columns[selector.get_support()].tolist()
        
        results = {}
        
        # 各モデルを学習
        for model_name, model in self.available_models.items():
            try:
                self.logger.info(f"{model_name}モデルを学習中...")
                
                # クロスバリデーション
                cv_scores = cross_val_score(
                    model, X_train_selected, y_train, 
                    cv=tscv, scoring='neg_mean_squared_error'
                )
                
                # モデル学習
                model.fit(X_train_selected, y_train)
                
                # 予測
                y_pred_train = model.predict(X_train_selected)
                y_pred_test = model.predict(X_test_selected)
                
                # 評価指標計算
                train_metrics = self._calculate_metrics(y_train, y_pred_train)
                test_metrics = self._calculate_metrics(y_test, y_pred_test)
                
                # 特徴量重要度（可能な場合）
                feature_importance = None
                if hasattr(model, 'feature_importances_'):
                    feature_importance = dict(zip(
                        selected_features, 
                        model.feature_importances_
                    ))
                elif hasattr(model, 'coef_'):
                    feature_importance = dict(zip(
                        selected_features, 
                        np.abs(model.coef_)
                    ))
                
                # 結果保存
                results[model_name] = {
                    'model': model,
                    'cv_scores': cv_scores,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'train_metrics': train_metrics,
                    'test_metrics': test_metrics,
                    'feature_importance': feature_importance,
                    'selected_features': selected_features
                }
                
                self.logger.info(f"{model_name}: CV Score={cv_scores.mean():.4f}±{cv_scores.std():.4f}")
                
            except Exception as e:
                self.logger.warning(f"{model_name}の学習でエラー: {e}")
                continue
        
        # 最良モデルを選択
        best_model_name = min(results.keys(), 
                            key=lambda x: results[x]['test_metrics']['rmse'])
        
        # モデルとスケーラーを保存
        self.models[target_col] = results[best_model_name]['model']
        self.scalers[target_col] = scaler
        self.feature_selectors[target_col] = selector
        self.feature_importance[target_col] = results[best_model_name]['feature_importance']
        self.model_performance[target_col] = results
        
        self.logger.info(f"最良モデル: {best_model_name}")
        return results
    
    def predict(self, df: pd.DataFrame, target_col: str) -> np.ndarray:
        """
        予測を実行
        
        Args:
            df: 予測対象データ
            target_col: 目的変数
            
        Returns:
            予測値
        """
        if target_col not in self.models:
            raise ValueError(f"モデル '{target_col}' が学習されていません")
        
        # 特徴量作成
        features_df = self.create_features(df)
        X, _ = self.prepare_training_data(features_df, target_col)
        
        # スケーリングと特徴量選択
        X_scaled = self.scalers[target_col].transform(X)
        X_selected = self.feature_selectors[target_col].transform(X_scaled)
        
        # 予測
        predictions = self.models[target_col].predict(X_selected)
        return predictions
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """評価指標を計算"""
        return {
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        }
    
    def save_models(self, save_path: Path):
        """モデルを保存"""
        save_path.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'models': self.models,
            'scalers': self.scalers,
            'feature_selectors': self.feature_selectors,
            'feature_importance': self.feature_importance,
            'model_performance': self.model_performance
        }
        
        joblib.dump(model_data, save_path / 'prediction_models.pkl')
        self.logger.info(f"モデルを保存しました: {save_path}")
    
    def load_models(self, load_path: Path):
        """モデルを読み込み"""
        model_data = joblib.load(load_path / 'prediction_models.pkl')
        
        self.models = model_data['models']
        self.scalers = model_data['scalers']
        self.feature_selectors = model_data['feature_selectors']
        self.feature_importance = model_data['feature_importance']
        self.model_performance = model_data['model_performance']
        
        self.logger.info(f"モデルを読み込みました: {load_path}")


class MarketVolatilityDetector:
    """
    市場変動検出システム
    EA開発向けの有意な変動を検出
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.volatility_thresholds = {}
        self.regime_models = {}
        
    def calculate_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        ボラティリティ関連特徴量を計算
        
        Args:
            df: Tickデータ
            
        Returns:
            ボラティリティ特徴量付きデータ
        """
        vol_df = df.copy()
        
        # 価格変動率の計算
        if 'price' in vol_df.columns:
            vol_df['price_return'] = vol_df['price'].pct_change()
            vol_df['price_return_abs'] = vol_df['price_return'].abs()
            
            # 各種ボラティリティ指標
            for window in [10, 20, 50, 100]:
                # 標準偏差ベースのボラティリティ
                vol_df[f'volatility_{window}'] = (
                    vol_df['price_return'].rolling(window=window).std() * np.sqrt(window)
                )
                
                # ATR風の指標
                vol_df[f'atr_{window}'] = (
                    vol_df['price_return_abs'].rolling(window=window).mean()
                )
                
                # 範囲ベースのボラティリティ
                vol_df[f'range_vol_{window}'] = (
                    vol_df['price'].rolling(window=window).max() - 
                    vol_df['price'].rolling(window=window).min()
                )
        
        # Tick頻度ベースのボラティリティ
        if 'timestamp' in vol_df.columns:
            vol_df['tick_interval'] = vol_df['timestamp'].diff().dt.total_seconds()
            
            for window in [10, 20, 50]:
                # Tick頻度の変動
                vol_df[f'tick_freq_vol_{window}'] = (
                    vol_df['tick_interval'].rolling(window=window).std()
                )
                
                # Tick密度
                vol_df[f'tick_density_{window}'] = (
                    window / vol_df['tick_interval'].rolling(window=window).sum()
                )
        
        # ボラティリティクラスター検出
        if 'volatility_20' in vol_df.columns:
            vol_df['vol_zscore'] = (
                (vol_df['volatility_20'] - vol_df['volatility_20'].mean()) / 
                vol_df['volatility_20'].std()
            )
            
            # ボラティリティレジーム
            vol_df['vol_regime'] = 0  # 低ボラティリティ
            vol_df.loc[vol_df['vol_zscore'] > 1, 'vol_regime'] = 1  # 中ボラティリティ
            vol_df.loc[vol_df['vol_zscore'] > 2, 'vol_regime'] = 2  # 高ボラティリティ
        
        # Garch風の条件付きボラティリティ
        if 'price_return' in vol_df.columns:
            vol_df['garch_vol'] = self._calculate_garch_volatility(vol_df['price_return'])
        
        return vol_df.fillna(method='ffill').fillna(0)
    
    def _calculate_garch_volatility(self, returns: pd.Series, alpha: float = 0.1, beta: float = 0.8) -> pd.Series:
        """GARCH風の条件付きボラティリティを計算"""
        vol = returns.std()  # 初期値
        garch_vol = []
        
        for ret in returns:
            vol = np.sqrt(alpha * ret**2 + beta * vol**2)
            garch_vol.append(vol)
        
        return pd.Series(garch_vol, index=returns.index)
    
    def detect_volatility_spikes(self, df: pd.DataFrame, threshold_std: float = 2.0) -> pd.DataFrame:
        """
        ボラティリティスパイクを検出
        
        Args:
            df: ボラティリティ特徴量付きデータ
            threshold_std: 閾値（標準偏差の倍数）
            
        Returns:
            スパイク検出結果付きデータ
        """
        spike_df = df.copy()
        
        # 各ボラティリティ指標でスパイクを検出
        vol_columns = [col for col in df.columns if 'volatility' in col or 'atr' in col]
        
        for col in vol_columns:
            if col in spike_df.columns:
                # Z-score計算
                mean_val = spike_df[col].rolling(window=100, min_periods=10).mean()
                std_val = spike_df[col].rolling(window=100, min_periods=10).std()
                z_score = (spike_df[col] - mean_val) / std_val
                
                # スパイク検出
                spike_df[f'{col}_spike'] = (z_score > threshold_std).astype(int)
                spike_df[f'{col}_zscore'] = z_score
        
        # 総合スパイクスコア
        spike_columns = [col for col in spike_df.columns if col.endswith('_spike')]
        if spike_columns:
            spike_df['total_spike_score'] = spike_df[spike_columns].sum(axis=1)
            spike_df['is_high_volatility'] = (spike_df['total_spike_score'] >= 2).astype(int)
        
        return spike_df
    
    def detect_regime_changes(self, df: pd.DataFrame, window: int = 50) -> pd.DataFrame:
        """
        市場レジーム変化を検出
        
        Args:
            df: データ
            window: 検出ウィンドウ
            
        Returns:
            レジーム変化検出結果付きデータ
        """
        regime_df = df.copy()
        
        # 価格変動の統計的特性の変化を検出
        if 'price_return' in regime_df.columns:
            # 移動平均と移動標準偏差
            regime_df['return_ma'] = regime_df['price_return'].rolling(window=window).mean()
            regime_df['return_std'] = regime_df['price_return'].rolling(window=window).std()
            
            # レジーム変化の検出（移動統計の急激な変化）
            regime_df['ma_change'] = regime_df['return_ma'].diff().abs()
            regime_df['std_change'] = regime_df['return_std'].diff().abs()
            
            # 変化の閾値（過去の変化の95パーセンタイル）
            ma_threshold = regime_df['ma_change'].rolling(window=window*2).quantile(0.95)
            std_threshold = regime_df['std_change'].rolling(window=window*2).quantile(0.95)
            
            # レジーム変化シグナル
            regime_df['regime_change_signal'] = (
                (regime_df['ma_change'] > ma_threshold) | 
                (regime_df['std_change'] > std_threshold)
            ).astype(int)
        
        # Tick頻度の変化
        if 'tick_interval' in regime_df.columns:
            # Tick頻度の移動統計
            regime_df['tick_freq_ma'] = regime_df['tick_interval'].rolling(window=window).mean()
            regime_df['tick_freq_std'] = regime_df['tick_interval'].rolling(window=window).std()
            
            # 頻度変化の検出
            regime_df['tick_freq_change'] = regime_df['tick_freq_ma'].diff().abs()
            freq_threshold = regime_df['tick_freq_change'].rolling(window=window*2).quantile(0.95)
            
            regime_df['tick_regime_change'] = (
                regime_df['tick_freq_change'] > freq_threshold
            ).astype(int)
        
        return regime_df
    
    def generate_trading_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        EA開発向けトレーディングシグナルを生成
        
        Args:
            df: 変動検出結果付きデータ
            
        Returns:
            シグナル付きデータ
        """
        signal_df = df.copy()
        
        # ボラティリティブレイクアウトシグナル
        if 'is_high_volatility' in signal_df.columns:
            signal_df['vol_breakout_signal'] = signal_df['is_high_volatility'].diff()
            signal_df['vol_enter_signal'] = (signal_df['vol_breakout_signal'] == 1).astype(int)
            signal_df['vol_exit_signal'] = (signal_df['vol_breakout_signal'] == -1).astype(int)
        
        # レジーム変化シグナル
        if 'regime_change_signal' in signal_df.columns:
            signal_df['regime_enter_signal'] = signal_df['regime_change_signal']
        
        # Tick効率性シグナル（効率的なTiming検出）
        if 'tick_count' in signal_df.columns and 'duration_seconds' in signal_df.columns:
            signal_df['tick_efficiency'] = signal_df['tick_count'] / (signal_df['duration_seconds'] + 1)
            
            # 効率性の急激な変化
            signal_df['efficiency_change'] = signal_df['tick_efficiency'].diff()
            eff_threshold = signal_df['efficiency_change'].abs().rolling(window=50).quantile(0.9)
            
            signal_df['efficiency_signal'] = (
                signal_df['efficiency_change'].abs() > eff_threshold
            ).astype(int)
        
        # 複合シグナル
        signal_columns = [col for col in signal_df.columns if col.endswith('_signal')]
        if len(signal_columns) > 1:
            signal_df['composite_signal'] = signal_df[signal_columns].sum(axis=1)
            signal_df['strong_signal'] = (signal_df['composite_signal'] >= 2).astype(int)
        
        return signal_df
    
    def analyze_signal_performance(self, df: pd.DataFrame, forward_periods: int = 10) -> Dict[str, Any]:
        """
        シグナルのパフォーマンスを分析
        
        Args:
            df: シグナル付きデータ
            forward_periods: 先行期間
            
        Returns:
            パフォーマンス分析結果
        """
        results = {}
        
        signal_columns = [col for col in df.columns if col.endswith('_signal')]
        
        for signal_col in signal_columns:
            if signal_col in df.columns and 'price_return' in df.columns:
                # シグナル発生時の先行リターン
                signal_returns = []
                signal_indices = df[df[signal_col] == 1].index
                
                for idx in signal_indices:
                    try:
                        # 先行期間のリターンを計算
                        end_idx = min(idx + forward_periods, len(df) - 1)
                        forward_return = df.loc[idx:end_idx, 'price_return'].sum()
                        signal_returns.append(forward_return)
                    except:
                        continue
                
                if signal_returns:
                    # パフォーマンス統計
                    signal_returns = np.array(signal_returns)
                    results[signal_col] = {
                        'signal_count': len(signal_returns),
                        'mean_return': signal_returns.mean(),
                        'std_return': signal_returns.std(),
                        'win_rate': (signal_returns > 0).mean(),
                        'sharpe_ratio': signal_returns.mean() / (signal_returns.std() + 1e-6),
                        'max_return': signal_returns.max(),
                        'min_return': signal_returns.min()
                    }
        
        return results


class EAOptimizationFramework:
    """
    EA最適化フレームワーク
    予測モデルと変動検出を統合したEA開発支援
    """
    
    def __init__(self, prediction_model: TickPredictionModel, 
                 volatility_detector: MarketVolatilityDetector,
                 logger: Optional[logging.Logger] = None):
        self.prediction_model = prediction_model
        self.volatility_detector = volatility_detector
        self.logger = logger or logging.getLogger(__name__)
        
    def create_ea_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """EA向け統合特徴量を作成"""
        # 予測モデルの特徴量
        ea_df = self.prediction_model.create_features(df)
        
        # ボラティリティ特徴量
        ea_df = self.volatility_detector.calculate_volatility_features(ea_df)
        
        # スパイク検出
        ea_df = self.volatility_detector.detect_volatility_spikes(ea_df)
        
        # レジーム変化検出
        ea_df = self.volatility_detector.detect_regime_changes(ea_df)
        
        # トレーディングシグナル
        ea_df = self.volatility_detector.generate_trading_signals(ea_df)
        
        return ea_df
    
    def optimize_ea_parameters(self, df: pd.DataFrame, 
                             parameter_ranges: Dict[str, List],
                             objective: str = 'sharpe_ratio') -> Dict[str, Any]:
        """
        EA パラメータの最適化
        
        Args:
            df: データ
            parameter_ranges: パラメータ範囲
            objective: 最適化目標
            
        Returns:
            最適化結果
        """
        from itertools import product
        
        # パラメータの組み合わせを生成
        param_names = list(parameter_ranges.keys())
        param_values = list(parameter_ranges.values())
        param_combinations = list(product(*param_values))
        
        results = []
        
        for params in param_combinations:
            param_dict = dict(zip(param_names, params))
            
            try:
                # パラメータを適用してシミュレーション
                performance = self._simulate_ea_performance(df, param_dict)
                
                results.append({
                    'parameters': param_dict,
                    'performance': performance
                })
                
            except Exception as e:
                self.logger.warning(f"パラメータ {param_dict} でエラー: {e}")
                continue
        
        # 最適パラメータを選択
        if results:
            best_result = max(results, key=lambda x: x['performance'].get(objective, 0))
            return {
                'best_parameters': best_result['parameters'],
                'best_performance': best_result['performance'],
                'all_results': results
            }
        
        return {'best_parameters': None, 'best_performance': None, 'all_results': []}
    
    def _simulate_ea_performance(self, df: pd.DataFrame, parameters: Dict[str, Any]) -> Dict[str, float]:
        """EA パフォーマンスをシミュレーション"""
        # 簡単なシミュレーション例
        # 実際のEAロジックに応じて実装
        
        # シグナル生成
        signals = df.get('strong_signal', pd.Series(0, index=df.index))
        returns = df.get('price_return', pd.Series(0, index=df.index))
        
        # 取引シミュレーション
        position = 0
        pnl = []
        
        for i in range(len(df)):
            if signals.iloc[i] == 1:
                position = 1  # エントリー
            elif i > 0 and position == 1:
                # 簡単な利益計算
                pnl.append(returns.iloc[i] * position)
                if len(pnl) >= parameters.get('hold_periods', 5):
                    position = 0  # 決済
        
        if pnl:
            pnl_array = np.array(pnl)
            return {
                'total_return': pnl_array.sum(),
                'sharpe_ratio': pnl_array.mean() / (pnl_array.std() + 1e-6),
                'win_rate': (pnl_array > 0).mean(),
                'max_drawdown': (pnl_array.cumsum().expanding().max() - pnl_array.cumsum()).max()
            }
        
        return {'total_return': 0, 'sharpe_ratio': 0, 'win_rate': 0, 'max_drawdown': 0}
    
    def generate_ea_report(self, df: pd.DataFrame, results: Dict[str, Any]) -> str:
        """EA開発レポートを生成"""
        report = []
        report.append("="*60)
        report.append("EA開発レポート")
        report.append("="*60)
        
        # データサマリー
        report.append(f"\n📊 データサマリー:")
        report.append(f"  期間: {len(df)}件のTick")
        report.append(f"  価格範囲: {df['price'].min():.4f} - {df['price'].max():.4f}")
        
        # 予測モデル結果
        if hasattr(self.prediction_model, 'model_performance'):
            report.append(f"\n🤖 予測モデル性能:")
            for target, performance in self.prediction_model.model_performance.items():
                best_model = min(performance.keys(), 
                               key=lambda x: performance[x]['test_metrics']['rmse'])
                metrics = performance[best_model]['test_metrics']
                report.append(f"  {target}:")
                report.append(f"    最良モデル: {best_model}")
                report.append(f"    RMSE: {metrics['rmse']:.4f}")
                report.append(f"    R²: {metrics['r2']:.4f}")
        
        # ボラティリティ検出結果
        if 'is_high_volatility' in df.columns:
            high_vol_rate = df['is_high_volatility'].mean()
            report.append(f"\n📈 ボラティリティ分析:")
            report.append(f"  高ボラティリティ率: {high_vol_rate*100:.1f}%")
        
        # シグナル分析
        signal_columns = [col for col in df.columns if col.endswith('_signal')]
        if signal_columns:
            report.append(f"\n🚀 シグナル分析:")
            for signal_col in signal_columns:
                signal_rate = df[signal_col].mean()
                report.append(f"  {signal_col}: {signal_rate*100:.1f}%の頻度")
        
        # 最適化結果
        if results.get('best_parameters'):
            report.append(f"\n⚙️ 最適パラメータ:")
            for param, value in results['best_parameters'].items():
                report.append(f"  {param}: {value}")
            
            performance = results['best_performance']
            report.append(f"\n📊 最適化結果:")
            report.append(f"  総リターン: {performance['total_return']:.4f}")
            report.append(f"  シャープレシオ: {performance['sharpe_ratio']:.4f}")
            report.append(f"  勝率: {performance['win_rate']*100:.1f}%")
        
        report.append("\n" + "="*60)
        
        return "\n".join(report)