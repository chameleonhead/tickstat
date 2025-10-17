# TickStat - Tickデータ分析プロジェクト

## プロジェクト概要

このプロジェクトは、金融市場のTickデータを分析し、価格変動パターンと時間的相関を調査するためのツールです。主な目的は、20pips上昇までのTick数を測定し、ラベル付けを行い、時間短縮との相関関係を分析することです。

## 主な機能

- Tickデータの読み込みと前処理
- 20pips上昇までのTick数の計測
- データのラベル付けとカテゴリ化  
- 時間的相関分析
- 統計的可視化とレポート生成

## プロジェクト構造

```
tickstat/
├── README.md                   # プロジェクト説明書
├── requirements.txt            # 依存関係
├── environment.yml             # Conda環境設定
├── config.py                   # 設定ファイル
├── main.py                     # メインエントリポイント
├── data/                       # データフォルダ
│   ├── raw/                    # 生データ
│   ├── processed/              # 処理済みデータ
│   └── output/                 # 分析結果
├── src/                        # ソースコード
│   ├── __init__.py
│   ├── data_loader.py          # データ読み込み
│   ├── tick_analyzer.py        # Tick分析
│   ├── labeling.py             # ラベル付け
│   ├── correlation_analysis.py # 相関分析
│   └── visualization.py        # 可視化
├── notebooks/                  # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_tick_analysis.ipynb
│   └── 03_correlation_study.ipynb
├── tests/                      # テストコード
│   ├── __init__.py
│   ├── test_data_loader.py
│   ├── test_tick_analyzer.py
│   └── test_labeling.py
└── docs/                       # ドキュメント
    └── analysis_methodology.md
```

## セットアップ手順

### 1. 環境構築（Miniconda使用）

```bash
# 仮想環境作成
conda create -n tickstat python=3.11 -y
conda activate tickstat

# 依存関係インストール
conda install -c conda-forge pandas numpy matplotlib seaborn jupyter scikit-learn -y
pip install -r requirements.txt
```

### 2. データの準備

1. `data/raw/`フォルダにTickデータファイルを配置
2. サポートフォーマット：CSV, JSON, Parquet
3. 期待されるデータ構造：
   - timestamp: タイムスタンプ
   - price: 価格
   - volume: 出来高（オプション）
   - bid/ask: ビッド/アスク価格（オプション）

### 3. 設定

`config.py`ファイルでパラメータを調整：
- TARGET_PIPS: 目標pip数（デフォルト：20）
- DATA_PATH: データファイルパス
- OUTPUT_PATH: 結果出力パス
- TIMEFRAME: 分析時間枠

## 使用方法

### 基本的な分析実行

```python
# メイン分析スクリプト実行
python main.py

# または対話的にJupyter Notebookで
jupyter notebook notebooks/01_data_exploration.ipynb
```

### カスタム分析

```python
from src.tick_analyzer import TickAnalyzer
from src.labeling import PipsLabeler

# アナライザー初期化
analyzer = TickAnalyzer(target_pips=20)
labeler = PipsLabeler()

# データ読み込み
data = analyzer.load_data('data/raw/tick_data.csv')

# 分析実行
results = analyzer.analyze_pips_progression(data)
labels = labeler.create_labels(results)

# 結果可視化
analyzer.plot_results(results)
```

## 分析手法

### 1. Tick数計測
- 20pips上昇達成までの必要Tick数を測定
- 複数の時間窓での計測
- 異なる市場条件での比較分析

### 2. ラベル付け戦略
- **Fast**: 短時間での達成
- **Normal**: 標準的な時間での達成  
- **Slow**: 長時間での達成
- **Failed**: 目標未達成

### 3. 相関分析
- 時間とTick数の相関
- 市場ボラティリティとの関係
- 時間帯による傾向分析

## 出力結果

- 統計サマリーレポート
- 相関係数行列
- 時系列プロット
- ヒストグラム・分布図
- 予測モデル性能指標

## 必要なライブラリ

- pandas: データ操作
- numpy: 数値計算
- matplotlib/seaborn: 可視化
- scikit-learn: 機械学習
- jupyter: ノートブック環境

## 貢献

1. このリポジトリをフォーク
2. 機能ブランチを作成
3. 変更をコミット
4. プルリクエストを送信

## ライセンス

MIT License

## 連絡先

プロジェクトに関する質問や提案は、Issuesページでお知らせください。