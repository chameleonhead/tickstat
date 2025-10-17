"""
相関分析モジュール - 時間とTick数の相関関係分析
"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, List
import logging
from scipy import stats
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

class CorrelationAnalyzer:
    """時間とTick数の相関分析を行うクラス"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.scaler = StandardScaler()
    
    def basic_correlation_analysis(self, labeled_df: pd.DataFrame) -> Dict:
        """
        基本的な相関分析
        
        Args:
            labeled_df: ラベル付きデータ
            
        Returns:
            dict: 相関分析結果
        """
        achieved_data = labeled_df[labeled_df['achieved'] == True].copy()
        
        if len(achieved_data) < 10:
            return {'error': '分析に十分なデータがありません（最低10件必要）'}
        
        # 基本的な相関係数
        time_tick_corr, time_tick_p = pearsonr(
            achieved_data['time_taken_seconds'], 
            achieved_data['tick_count']
        )
        
        time_tick_spearman, time_tick_spearman_p = spearmanr(
            achieved_data['time_taken_seconds'], 
            achieved_data['tick_count']
        )
        
        # 他の変数との相関
        correlations = {
            'time_vs_tick': {
                'pearson_r': time_tick_corr,
                'pearson_p_value': time_tick_p,
                'spearman_r': time_tick_spearman,
                'spearman_p_value': time_tick_spearman_p,
                'interpretation': self._interpret_correlation(time_tick_corr, time_tick_p)
            }
        }
        
        # オーバーシュートとの相関（存在する場合）
        if 'overshoot_pips' in achieved_data.columns:
            overshoot_time_corr, overshoot_time_p = pearsonr(
                achieved_data['overshoot_pips'], 
                achieved_data['time_taken_seconds']
            )
            overshoot_tick_corr, overshoot_tick_p = pearsonr(
                achieved_data['overshoot_pips'], 
                achieved_data['tick_count']
            )
            
            correlations['overshoot_vs_time'] = {
                'pearson_r': overshoot_time_corr,
                'pearson_p_value': overshoot_time_p,
                'interpretation': self._interpret_correlation(overshoot_time_corr, overshoot_time_p)
            }
            
            correlations['overshoot_vs_tick'] = {
                'pearson_r': overshoot_tick_corr,
                'pearson_p_value': overshoot_tick_p,
                'interpretation': self._interpret_correlation(overshoot_tick_corr, overshoot_tick_p)
            }
        
        # パフォーマンススコアとの相関（存在する場合）
        if 'performance_score' in achieved_data.columns:
            perf_time_corr, perf_time_p = pearsonr(
                achieved_data['performance_score'], 
                achieved_data['time_taken_seconds']
            )
            perf_tick_corr, perf_tick_p = pearsonr(
                achieved_data['performance_score'], 
                achieved_data['tick_count']
            )
            
            correlations['performance_vs_time'] = {
                'pearson_r': perf_time_corr,
                'pearson_p_value': perf_time_p,
                'interpretation': self._interpret_correlation(perf_time_corr, perf_time_p)
            }
            
            correlations['performance_vs_tick'] = {
                'pearson_r': perf_tick_corr,
                'pearson_p_value': perf_tick_p,
                'interpretation': self._interpret_correlation(perf_tick_corr, perf_tick_p)
            }
        
        return correlations
    
    def _interpret_correlation(self, r: float, p_value: float) -> str:
        """相関係数の解釈"""
        if p_value > 0.05:
            return "統計的に有意でない相関"
        
        abs_r = abs(r)
        if abs_r >= 0.8:
            strength = "非常に強い"
        elif abs_r >= 0.6:
            strength = "強い"
        elif abs_r >= 0.4:
            strength = "中程度の"
        elif abs_r >= 0.2:
            strength = "弱い"
        else:
            strength = "非常に弱い"
        
        direction = "正の" if r > 0 else "負の"
        
        return f"{strength}{direction}相関 (r={r:.3f}, p={p_value:.3f})"
    
    def regression_analysis(self, labeled_df: pd.DataFrame) -> Dict:
        """
        回帰分析によるTick数予測
        
        Args:
            labeled_df: ラベル付きデータ
            
        Returns:
            dict: 回帰分析結果
        """
        achieved_data = labeled_df[labeled_df['achieved'] == True].copy()
        
        if len(achieved_data) < 20:
            return {'error': '回帰分析に十分なデータがありません（最低20件必要）'}
        
        # 特徴量とターゲットの準備
        X = achieved_data[['time_taken_seconds']].values
        y = achieved_data['tick_count'].values
        
        # データ分割
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # 標準化
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # 回帰モデル訓練
        model = LinearRegression()
        model.fit(X_train_scaled, y_train)
        
        # 予測
        y_train_pred = model.predict(X_train_scaled)
        y_test_pred = model.predict(X_test_scaled)
        
        # 評価指標
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        
        regression_results = {
            'model_coefficients': {
                'intercept': model.intercept_,
                'slope': model.coef_[0]
            },
            'performance': {
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse
            },
            'equation': f"Tick数 = {model.coef_[0]:.3f} × 時間(標準化) + {model.intercept_:.3f}",
            'interpretation': self._interpret_regression_results(test_r2, test_rmse)
        }
        
        return regression_results
    
    def _interpret_regression_results(self, r2: float, rmse: float) -> str:
        """回帰結果の解釈"""
        if r2 >= 0.8:
            quality = "優秀"
        elif r2 >= 0.6:
            quality = "良好"
        elif r2 >= 0.4:
            quality = "普通"
        elif r2 >= 0.2:
            quality = "やや不十分"
        else:
            quality = "不十分"
        
        return f"予測精度: {quality} (R²={r2:.3f}, RMSE={rmse:.1f})"
    
    def time_series_correlation(self, labeled_df: pd.DataFrame) -> Dict:
        """
        時系列での相関変化分析
        
        Args:
            labeled_df: ラベル付きデータ
            
        Returns:
            dict: 時系列相関分析結果
        """
        achieved_data = labeled_df[labeled_df['achieved'] == True].copy()
        achieved_data = achieved_data.sort_values('start_time')
        
        if len(achieved_data) < 50:
            return {'error': '時系列分析に十分なデータがありません（最低50件必要）'}
        
        # 移動窓での相関計算
        window_size = min(50, len(achieved_data) // 4)
        correlations_over_time = []
        
        for i in range(window_size, len(achieved_data)):
            window_data = achieved_data.iloc[i-window_size:i]
            corr, p_val = pearsonr(
                window_data['time_taken_seconds'], 
                window_data['tick_count']
            )
            
            correlations_over_time.append({
                'end_time': window_data.iloc[-1]['start_time'],
                'correlation': corr,
                'p_value': p_val,
                'sample_size': len(window_data)
            })
        
        corr_df = pd.DataFrame(correlations_over_time)
        
        # トレンド分析
        correlation_trend = np.polyfit(range(len(corr_df)), corr_df['correlation'], 1)[0]
        
        time_series_results = {
            'correlation_time_series': corr_df.to_dict('records'),
            'trend_slope': correlation_trend,
            'trend_interpretation': self._interpret_trend(correlation_trend),
            'average_correlation': corr_df['correlation'].mean(),
            'correlation_volatility': corr_df['correlation'].std(),
            'window_size': window_size
        }
        
        return time_series_results
    
    def _interpret_trend(self, slope: float) -> str:
        """トレンドの解釈"""
        if abs(slope) < 0.001:
            return "相関は時間的に安定"
        elif slope > 0:
            return f"相関が時間と共に増加傾向 (傾き: {slope:.4f})"
        else:
            return f"相関が時間と共に減少傾向 (傾き: {slope:.4f})"
    
    def label_based_correlation(self, labeled_df: pd.DataFrame) -> Dict:
        """
        ラベル別の相関分析
        
        Args:
            labeled_df: ラベル付きデータ
            
        Returns:
            dict: ラベル別相関分析結果
        """
        achieved_data = labeled_df[labeled_df['achieved'] == True].copy()
        
        if 'label' not in achieved_data.columns:
            return {'error': 'ラベル情報がありません'}
        
        label_correlations = {}
        
        for label in achieved_data['label'].unique():
            if pd.isna(label):
                continue
            
            label_data = achieved_data[achieved_data['label'] == label]
            
            if len(label_data) < 10:
                label_correlations[label] = {
                    'error': f'データ不足 (n={len(label_data)})'
                }
                continue
            
            corr, p_val = pearsonr(
                label_data['time_taken_seconds'], 
                label_data['tick_count']
            )
            
            label_correlations[label] = {
                'sample_size': len(label_data),
                'correlation': corr,
                'p_value': p_val,
                'interpretation': self._interpret_correlation(corr, p_val),
                'time_stats': {
                    'mean': label_data['time_taken_seconds'].mean(),
                    'std': label_data['time_taken_seconds'].std()
                },
                'tick_stats': {
                    'mean': label_data['tick_count'].mean(),
                    'std': label_data['tick_count'].std()
                }
            }
        
        return label_correlations
    
    def comprehensive_analysis_report(self, labeled_df: pd.DataFrame) -> Dict:
        """
        包括的な相関分析レポート
        
        Args:
            labeled_df: ラベル付きデータ
            
        Returns:
            dict: 包括的分析結果
        """
        self.logger.info("包括的相関分析を開始します")
        
        report = {
            'basic_correlations': self.basic_correlation_analysis(labeled_df),
            'regression_analysis': self.regression_analysis(labeled_df),
            'time_series_analysis': self.time_series_correlation(labeled_df),
            'label_based_analysis': self.label_based_correlation(labeled_df)
        }
        
        # サマリーの生成
        basic_corr = report['basic_correlations'].get('time_vs_tick', {})
        main_correlation = basic_corr.get('pearson_r', 0)
        
        summary = {
            'main_findings': {
                'primary_correlation': main_correlation,
                'correlation_strength': self._classify_correlation_strength(abs(main_correlation)),
                'statistical_significance': basic_corr.get('pearson_p_value', 1) < 0.05,
                'sample_size': len(labeled_df[labeled_df['achieved'] == True])
            },
            'recommendations': self._generate_recommendations(report)
        }
        
        report['summary'] = summary
        
        self.logger.info("相関分析が完了しました")
        return report
    
    def _classify_correlation_strength(self, abs_corr: float) -> str:
        """相関の強さの分類"""
        if abs_corr >= 0.8:
            return "very_strong"
        elif abs_corr >= 0.6:
            return "strong"
        elif abs_corr >= 0.4:
            return "moderate"
        elif abs_corr >= 0.2:
            return "weak"
        else:
            return "very_weak"
    
    def _generate_recommendations(self, analysis_report: Dict) -> List[str]:
        """分析結果に基づく推奨事項の生成"""
        recommendations = []
        
        basic_corr = analysis_report.get('basic_correlations', {}).get('time_vs_tick', {})
        main_correlation = basic_corr.get('pearson_r', 0)
        p_value = basic_corr.get('pearson_p_value', 1)
        
        if p_value < 0.05:
            if abs(main_correlation) > 0.6:
                recommendations.append("時間とTick数の間に強い相関があります。時間予測にTick数を活用できる可能性があります。")
            elif abs(main_correlation) > 0.3:
                recommendations.append("時間とTick数の間に中程度の相関があります。追加の要因分析を推奨します。")
            else:
                recommendations.append("時間とTick数の相関は弱いです。他の要因の調査を検討してください。")
        else:
            recommendations.append("時間とTick数の間に統計的に有意な相関は見られません。")
        
        # 回帰分析結果に基づく推奨
        regression = analysis_report.get('regression_analysis', {})
        if 'performance' in regression:
            test_r2 = regression['performance'].get('test_r2', 0)
            if test_r2 > 0.5:
                recommendations.append("回帰モデルによる予測が有効です。実用化を検討できます。")
            else:
                recommendations.append("現在のモデルでは予測精度が限定的です。特徴量の追加を検討してください。")
        
        return recommendations