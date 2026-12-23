# CoPath

[English](README.md) · [中文](README_zh.md)

## 論文

[対比駆動の多尺度病理画像解析による正確で解釈可能な神経芽細胞腫診断](https://arxiv.org/abs/2504.13754) · [補足資料](Supp/Supplementary%20Material.pdf)

## ディレクトリ構成

```text
CoPath/
├── train.py
├── val.py
├── wsi.py
├── configs/
│   └── pathvote.json
├── src/
│   ├── models/
│   │   ├── cohisnet.py
│   │   ├── cmif.py
│   │   └── checkpoints.py
│   ├── efficient_kan/
│   │   ├── kan.py
│   │   └── cubic.py
│   ├── data/
│   │   └── dataset.py
│   ├── engine/
│   │   ├── loops.py
│   │   └── metrics.py
│   └── wsi/
│       ├── tissue_prior.py
│       ├── pathvote.py
│       └── voting.py
├── Supp/
├── WSI_thumbnails/
├── requirements.txt
├── LICENSE
├── README.md
├── README_zh.md
└── README_ja.md
```

- [train.py](train.py) はラベル付きパッチで CoHisNet を学習します。
- [val.py](val.py) は保存したモデルをパッチ単位で評価します。
- [wsi.py](wsi.py) は組織分類器の学習、ハード投票、PathVote に対応します。

## 環境設定

リポジトリのルートで実行します。

```bash
conda create -n CoHisNet python=3.8.20
conda activate CoHisNet
python -m pip install -r requirements.txt
```

## データの配置

患者が重複しないように学習用とテスト用に分割し、両方に同じクラス名のフォルダを用意します。以下は切り出し済みパッチを使う 5 クラス分類の例です。組織成分のラベルは PathVote でのみ必要です。

```text
dataset/
├── train/
│   ├── D/
│   ├── GN/
│   ├── GNBi/
│   ├── PD/
│   └── UD/
└── test/
    ├── D/
    │   ├── S001_0001.png
    │   └── S001_0002.png
    ├── GN/
    ├── GNBi/
    ├── PD/
    └── UD/

tissue/
└── train/
    ├── neu/
    ├── sch/
    └── other/
```

WSI 評価では `--id-field 0` がファイル名をアンダースコアで区切り、先頭の要素をスライド ID として使います。上の 2 枚はどちらも `S001` に属します。各 ID は 1 枚のスライドと 1 つのクラスに対応させます。

## パッチ分類

![CoHisNet](https://github.com/user-attachments/assets/24950147-6ba7-42ff-89e0-6ed6fc3d0bba)

### CoHisNet の学習

```bash
python train.py --data-path dataset --variant micro --num-classes 5 --output-dir runs/micro
```

### パッチの評価

```bash
python val.py --data-path dataset --weights runs/micro/final.pth
```

`dataset/test/` を評価し、指標と混同行列を `runs/micro/final.test.txt` に追記します。

## スライド単位の分類

![wsi-vote](https://github.com/user-attachments/assets/c8223b14-4243-427d-92e3-1638f218110c)

### ハード投票

```bash
python wsi.py hard --data-path dataset --weights runs/micro/final.pth --id-field 0 --output runs/micro/hard.json
```

### PathVote

まず固定した CoHisNet で 3 種類の組織の特徴を抽出し、SVM を学習します。PathVote には同じチェックポイントを使います。`neu`、`sch`、`other` はそれぞれ神経網、シュワン細胞性間質、その他の組織です。

```bash
python wsi.py prior --data-path tissue --weights runs/micro/final.pth --output runs/micro/tissue.joblib
python wsi.py pathvote --data-path dataset --weights runs/micro/final.pth --svm runs/micro/tissue.joblib --id-field 0 --output runs/micro/pathvote.json
```

WSI コマンドでは毎回新しい出力ファイル名を指定します。JSON にはスライドごとの予測、クラス確率、全体の指標が含まれます。

## データセットの収集と前処理

![data](https://github.com/user-attachments/assets/efadaa36-172e-4d36-85fc-6adbe35390c6)

## 謝辞

[Swin-Transformer](https://github.com/microsoft/Swin-Transformer)

[efficient-kan](https://github.com/Blealtan/efficient-kan)

[ConDSeg](https://github.com/Mengqi-Lei/ConDSeg)

[SCKansformer](https://github.com/JustlfC03/SCKansformer)
