"""
可視化モジュール - 分析結果の可視化とレポート生成
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple
import logging
from pathlib import Path

from config import VISUALIZATION_CONFIG, DATA_PATHS

class TickVisualizer:
    """Tick分析結果の可視化を行うクラス"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        
        # matplotlib設定
        plt.style.use('seaborn-v0_8')
        plt.rcParams['figure.figsize'] = VISUALIZATION_CONFIG['FIGURE_SIZE']
        plt.rcParams['figure.dpi'] = VISUALIZATION_CONFIG['DPI']
        plt.rcParams['font.size'] = 10
        
        # 日本語フォント設定（可能であれば）
        try:
            plt.rcParams['font.family'] = 'DejaVu Sans'
        except:
            pass
    
    def plot_tick_time_correlation(self, labeled_df: pd.DataFrame, save_path: Optional[str] = None) -> None:
        """
        Tick数と時間の相関散布図
        
        Args:
            labeled_df: ラベル付きデータ
            save_path: 保存パス（指定しない場合は表示のみ）
        """
        achieved_data = labeled_df[labeled_df['achieved'] == True].copy()
        
        if len(achieved_data) == 0:
            self.logger.warning("プロット用のデータがありません")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 散布図
        if 'label' in achieved_data.columns:
            sns.scatterplot(data=achieved_data, 
                          x='time_taken_seconds', 
                          y='tick_count',
                          hue='label',
                          alpha=0.7,
                          ax=ax1)
        else:
            sns.scatterplot(data=achieved_data, 
                          x='time_taken_seconds', 
                          y='tick_count',
                          alpha=0.7,
                          ax=ax1)
        
        ax1.set_xlabel('時間 (秒)')
        ax1.set_ylabel('Tick数')
        ax1.set_title('Tick数 vs 時間の関係')
        
        # 相関トレンドライン
        sns.regplot(data=achieved_data, 
                   x='time_taken_seconds', 
                   y='tick_count',
                   scatter=False,
                   color='red',
                   ax=ax1)
        
        # 相関係数を計算して表示
        correlation = achieved_data['time_taken_seconds'].corr(achieved_data['tick_count'])
        ax1.text(0.05, 0.95, f'相関係数: {correlation:.3f}', 
                transform=ax1.transAxes, fontsize=12, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        # 密度プロット（matplotlibのhexbinを使用）
        ax2.hexbin(achieved_data['time_taken_seconds'], 
                  achieved_data['tick_count'],
                  gridsize=20,
                  cmap='Blues')
        ax2.set_xlabel('時間 (秒)')
        ax2.set_ylabel('Tick数')
        ax2.set_title('密度分布')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            self.logger.info(f"散布図を保存しました: {save_path}")
        else:
            plt.show()
    
    def plot_distributions(self, labeled_df: pd.DataFrame, save_path: Optional[str] = None) -> None:
        """
        Tick数と時間の分布図
        
        Args:
            labeled_df: ラベル付きデータ
            save_path: 保存パス
        """
        achieved_data = labeled_df[labeled_df['achieved'] == True].copy()
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Tick数のヒストグラム
        sns.histplot(data=achieved_data, x='tick_count', bins=30, ax=axes[0,0])
        axes[0,0].set_title('Tick数の分布')
        axes[0,0].axvline(achieved_data['tick_count'].mean(), color='red', linestyle='--', 
                         label=f'平均: {achieved_data["tick_count"].mean():.1f}')
        axes[0,0].legend()
        
        # 時間のヒストグラム
        sns.histplot(data=achieved_data, x='time_taken_seconds', bins=30, ax=axes[0,1])
        axes[0,1].set_title('時間の分布')
        axes[0,1].axvline(achieved_data['time_taken_seconds'].mean(), color='red', linestyle='--',
                         label=f'平均: {achieved_data["time_taken_seconds"].mean():.1f}秒')
        axes[0,1].legend()
        
        # ラベル別Tick数（ラベルが存在する場合）
        if 'label' in achieved_data.columns:
            sns.boxplot(data=achieved_data, x='label', y='tick_count', ax=axes[1,0])
            axes[1,0].set_title('ラベル別Tick数')
            axes[1,0].tick_params(axis='x', rotation=45)
            
            sns.boxplot(data=achieved_data, x='label', y='time_taken_seconds', ax=axes[1,1])
            axes[1,1].set_title('ラベル別時間')
            axes[1,1].tick_params(axis='x', rotation=45)
        else:
            # ラベルがない場合はQQプロット
            from scipy import stats
            stats.probplot(achieved_data['tick_count'], dist="norm", plot=axes[1,0])
            axes[1,0].set_title('Tick数のQ-Qプロット')
            
            stats.probplot(achieved_data['time_taken_seconds'], dist="norm", plot=axes[1,1])
            axes[1,1].set_title('時間のQ-Qプロット')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            self.logger.info(f"分布図を保存しました: {save_path}")
        else:
            plt.show()
    
    def plot_time_series(self, labeled_df: pd.DataFrame, save_path: Optional[str] = None) -> None:
        """
        時系列プロット
        
        Args:
            labeled_df: ラベル付きデータ
            save_path: 保存パス
        """
        achieved_data = labeled_df[labeled_df['achieved'] == True].copy()
        achieved_data = achieved_data.sort_values('start_time')
        
        fig, axes = plt.subplots(3, 1, figsize=(15, 12))
        
        # Tick数の時系列
        axes[0].plot(achieved_data['start_time'], achieved_data['tick_count'], 
                    alpha=0.7, marker='o', markersize=3)
        axes[0].set_title('Tick数の時系列変化')
        axes[0].set_ylabel('Tick数')
        axes[0].grid(True, alpha=0.3)
        
        # 移動平均を追加
        if len(achieved_data) > 10:
            window = min(50, len(achieved_data) // 10)
            rolling_mean = achieved_data['tick_count'].rolling(window=window).mean()
            axes[0].plot(achieved_data['start_time'], rolling_mean, 
                        color='red', linewidth=2, label=f'{window}期間移動平均')
            axes[0].legend()
        
        # 時間の時系列
        axes[1].plot(achieved_data['start_time'], achieved_data['time_taken_seconds'], 
                    alpha=0.7, marker='o', markersize=3, color='orange')
        axes[1].set_title('所要時間の時系列変化')
        axes[1].set_ylabel('時間 (秒)')
        axes[1].grid(True, alpha=0.3)
        
        # パフォーマンススコアの時系列（存在する場合）
        if 'performance_score' in achieved_data.columns:
            axes[2].plot(achieved_data['start_time'], achieved_data['performance_score'], 
                        alpha=0.7, marker='o', markersize=3, color='green')
            axes[2].set_title('パフォーマンススコアの時系列変化')
            axes[2].set_ylabel('スコア')
            axes[2].set_xlabel('時間')
            axes[2].grid(True, alpha=0.3)
        else:
            # 成功率を計算
            success_rate = labeled_df.groupby(pd.Grouper(key='start_time', freq='1H'))['achieved'].mean()
            axes[2].plot(success_rate.index, success_rate.values, 
                        marker='o', markersize=4, color='purple')
            axes[2].set_title('時間別成功率')
            axes[2].set_ylabel('成功率')
            axes[2].set_xlabel('時間')
            axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            self.logger.info(f"時系列プロットを保存しました: {save_path}")
        else:
            plt.show()
    
    def create_interactive_dashboard(self, labeled_df: pd.DataFrame, save_path: Optional[str] = None) -> None:
        """
        インタラクティブダッシュボードを作成
        
        Args:
            labeled_df: ラベル付きデータ
            save_path: 保存パス（HTML）
        """
        achieved_data = labeled_df[labeled_df['achieved'] == True].copy()
        
        # サブプロットの作成
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Tick数 vs 時間', 'Tick数分布', '時間分布', 'ラベル別統計'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # 散布図
        if 'label' in achieved_data.columns:
            for label in achieved_data['label'].unique():
                label_data = achieved_data[achieved_data['label'] == label]
                fig.add_trace(
                    go.Scatter(x=label_data['time_taken_seconds'], 
                             y=label_data['tick_count'],
                             mode='markers',
                             name=label,
                             opacity=0.7),
                    row=1, col=1
                )
        else:
            fig.add_trace(
                go.Scatter(x=achieved_data['time_taken_seconds'], 
                         y=achieved_data['tick_count'],
                         mode='markers',
                         name='データ',
                         opacity=0.7),
                row=1, col=1
            )
        
        # Tick数のヒストグラム
        fig.add_trace(
            go.Histogram(x=achieved_data['tick_count'], name='Tick数'),
            row=1, col=2
        )
        
        # 時間のヒストグラム
        fig.add_trace(
            go.Histogram(x=achieved_data['time_taken_seconds'], name='時間'),
            row=2, col=1
        )
        
        # ラベル別統計（ボックスプロット）
        if 'label' in achieved_data.columns:
            fig.add_trace(
                go.Box(x=achieved_data['label'], 
                      y=achieved_data['tick_count'],
                      name='ラベル別Tick数'),
                row=2, col=2
            )
        
        # レイアウト更新
        fig.update_layout(
            height=800,
            title_text="Tick分析ダッシュボード",
            showlegend=True
        )
        
        fig.update_xaxes(title_text="時間 (秒)", row=1, col=1)
        fig.update_yaxes(title_text="Tick数", row=1, col=1)
        
        if save_path:
            fig.write_html(save_path)
            self.logger.info(f"インタラクティブダッシュボードを保存しました: {save_path}")
        else:
            fig.show()
    
    def plot_correlation_heatmap(self, correlation_results: Dict, save_path: Optional[str] = None) -> None:
        """
        相関行列のヒートマップ
        
        Args:
            correlation_results: 相関分析結果
            save_path: 保存パス
        """
        # 相関データを抽出
        correlations = {}
        basic_corr = correlation_results.get('basic_correlations', {})
        
        for key, value in basic_corr.items():
            if isinstance(value, dict) and 'pearson_r' in value:
                correlations[key.replace('_vs_', ' vs ')] = value['pearson_r']
        
        if not correlations:
            self.logger.warning("プロット用の相関データがありません")
            return
        
        # データフレーム作成
        corr_df = pd.DataFrame(list(correlations.items()), columns=['変数ペア', '相関係数'])
        
        # プロット
        plt.figure(figsize=(10, 6))
        bars = plt.bar(range(len(corr_df)), corr_df['相関係数'])
        
        # 色分け（正負で）
        for i, (bar, corr) in enumerate(zip(bars, corr_df['相関係数'])):
            if corr > 0:
                bar.set_color('skyblue')
            else:
                bar.set_color('lightcoral')
        
        plt.xticks(range(len(corr_df)), corr_df['変数ペア'], rotation=45, ha='right')
        plt.ylabel('相関係数')
        plt.title('変数間相関係数')
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        plt.grid(True, alpha=0.3)
        
        # 相関値をバーの上に表示
        for i, (bar, corr) in enumerate(zip(bars, corr_df['相関係数'])):
            plt.text(i, corr + (0.02 if corr > 0 else -0.05), f'{corr:.3f}', 
                    ha='center', va='bottom' if corr > 0 else 'top')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            self.logger.info(f"相関ヒートマップを保存しました: {save_path}")
        else:
            plt.show()
    
    def generate_summary_report(self, 
                              labeled_df: pd.DataFrame,
                              correlation_results: Dict,
                              statistics: Dict,
                              output_dir: Optional[Path] = None) -> str:
        """
        総合レポートの生成
        
        Args:
            labeled_df: ラベル付きデータ
            correlation_results: 相関分析結果
            statistics: 統計情報
            output_dir: 出力ディレクトリ
            
        Returns:
            str: レポートファイルパス
        """
        if output_dir is None:
            output_dir = DATA_PATHS['output']
        
        # 各プロットを生成
        plots_dir = output_dir / 'plots'
        plots_dir.mkdir(exist_ok=True)
        
        self.plot_tick_time_correlation(labeled_df, plots_dir / 'correlation_scatter.png')
        self.plot_distributions(labeled_df, plots_dir / 'distributions.png')
        self.plot_time_series(labeled_df, plots_dir / 'time_series.png')
        self.plot_correlation_heatmap(correlation_results, plots_dir / 'correlation_heatmap.png')
        self.create_interactive_dashboard(labeled_df, plots_dir / 'dashboard.html')
        
        # テキストレポートの生成
        report_path = output_dir / 'analysis_report.txt'
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("Tickデータ分析レポート\n")
            f.write("=" * 50 + "\n\n")
            
            # 基本統計
            f.write("1. 基本統計情報\n")
            f.write("-" * 20 + "\n")
            achieved_data = labeled_df[labeled_df['achieved'] == True]
            f.write(f"総サンプル数: {len(labeled_df)}\n")
            f.write(f"目標達成数: {len(achieved_data)}\n")
            f.write(f"成功率: {len(achieved_data)/len(labeled_df)*100:.1f}%\n\n")
            
            if len(achieved_data) > 0:
                f.write(f"平均Tick数: {achieved_data['tick_count'].mean():.1f}\n")
                f.write(f"平均時間: {achieved_data['time_taken_seconds'].mean():.1f}秒\n")
                f.write(f"Tick数標準偏差: {achieved_data['tick_count'].std():.1f}\n")
                f.write(f"時間標準偏差: {achieved_data['time_taken_seconds'].std():.1f}秒\n\n")
            
            # 相関分析結果
            f.write("2. 相関分析結果\n")
            f.write("-" * 20 + "\n")
            basic_corr = correlation_results.get('basic_correlations', {}).get('time_vs_tick', {})
            if basic_corr:
                f.write(f"時間 vs Tick数の相関係数: {basic_corr.get('pearson_r', 0):.3f}\n")
                f.write(f"p値: {basic_corr.get('pearson_p_value', 1):.3f}\n")
                f.write(f"解釈: {basic_corr.get('interpretation', 'N/A')}\n\n")
            
            # 推奨事項
            summary = correlation_results.get('summary', {})
            recommendations = summary.get('recommendations', [])
            if recommendations:
                f.write("3. 推奨事項\n")
                f.write("-" * 20 + "\n")
                for i, rec in enumerate(recommendations, 1):
                    f.write(f"{i}. {rec}\n")
        
        self.logger.info(f"総合レポートを生成しました: {report_path}")
        return str(report_path)