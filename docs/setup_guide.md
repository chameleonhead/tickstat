# Tickデータ分析プロジェクト セットアップガイド

## Minicondaのインストール（まだインストールしていない場合）

1. [Miniconda公式サイト](https://docs.conda.io/en/latest/miniconda.html)からダウンロード
2. Windowsの場合、インストール後にAnaconda Promptを開く
3. 以下のコマンドでPATHが通っているか確認：
   ```
   conda --version
   ```

## プロジェクト環境のセットアップ

### 1. 仮想環境の作成
```bash
# プロジェクト専用の環境を作成
conda create -n tickstat python=3.11 -y

# 環境をアクティベート
conda activate tickstat
```

### 2. 必要なライブラリのインストール
```bash
# Condaでインストール
conda install -c conda-forge pandas numpy matplotlib seaborn scikit-learn jupyter scipy statsmodels openpyxl -y

# pipで追加ライブラリをインストール
pip install plotly pyarrow tqdm
```

または、environment.ymlを使用：
```bash
conda env create -f environment.yml
```

### 3. Jupyter Notebookの起動
```bash
# Jupyter Notebookを起動
jupyter notebook

# または Jupyter Labを使用
jupyter lab
```

## プロジェクトの実行方法

### メイン分析スクリプトの実行
```bash
# 環境をアクティベート
conda activate tickstat

# メイン分析を実行
python main.py
```

### ノートブックでの分析
1. Jupyter Notebookを起動
2. `notebooks/01_data_exploration.ipynb`を開く
3. セルを順番に実行

## データの準備

1. `data/raw/`フォルダにTickデータファイル（CSV形式）を配置
2. 期待されるデータ構造：
   - timestamp: タイムスタンプ
   - price: 価格
   - volume: 出来高（オプション）

## 結果の確認

- 分析結果は`data/output/`フォルダに保存されます
- プロットは`data/output/plots/`フォルダに保存されます
- レポートファイルで結果を確認できます

## トラブルシューティング

### Condaコマンドが認識されない場合
1. Anaconda PromptまたはConda Promptを使用
2. システムのPATH設定を確認
3. Minicondaの再インストールを検討

### ライブラリインポートエラー
```bash
# 環境が正しくアクティベートされているか確認
conda info --envs

# 必要なライブラリを再インストール
pip install -r requirements.txt
```

### メモリエラー
- データサイズが大きい場合は、チャンクサイズを調整
- `config.py`の`PARALLEL_CONFIG`を変更