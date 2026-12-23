# CoPath

[English](README.md) · [中文](README_zh.md)

## 论文

[Towards Accurate and Interpretable Neuroblastoma Diagnosis via Contrastive Multi-scale Pathological Image Analysis](https://arxiv.org/abs/2504.13754) · [补充材料](Supp/Supplementary%20Material.pdf)

#### 通过对比驱动的多尺度病理图像分析进行准确且可解释的神经母细胞瘤诊断

## 仓库结构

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

- [train.py](train.py) 用带类别标签的图像块训练 CoHisNet。
- [val.py](val.py) 加载模型权重，逐图评价分类性能。
- [wsi.py](wsi.py) 提供组织分类器训练、硬投票和 PathVote 三个子命令。

## 环境配置

在仓库根目录运行以下命令。

```bash
conda create -n CoHisNet python=3.8.20
conda activate CoHisNet
python -m pip install -r requirements.txt
```

## 数据目录

先按患者划分训练集和测试集，两侧类别目录名保持一致。下例使用已切好的五分类图像块。只有 PathVote 需要额外的组织成分标注。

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

WSI 评价时，`--id-field 0` 取文件名按下划线分隔后的第一段作为切片编号。示例中的两张图都属于 `S001`。同一编号只能对应一张切片和一个类别。

## 图像块分类

![CoHisNet](https://github.com/user-attachments/assets/24950147-6ba7-42ff-89e0-6ed6fc3d0bba)

### 训练 CoHisNet

```bash
python train.py --data-path dataset --variant micro --num-classes 5 --output-dir runs/micro
```

### 逐图评价

```bash
python val.py --data-path dataset --weights runs/micro/final.pth
```

脚本读取 `dataset/test/`，将指标和混淆矩阵追加到 `runs/micro/final.test.txt`。

## 切片级分类

![wsi-vote](https://github.com/user-attachments/assets/c8223b14-4243-427d-92e3-1638f218110c)

### 硬投票

```bash
python wsi.py hard --data-path dataset --weights runs/micro/final.pth --id-field 0 --output runs/micro/hard.json
```

### PathVote

先用冻结的 CoHisNet 提取三类组织特征并训练 SVM，再用同一份模型权重执行 PathVote。`neu`、`sch` 和 `other` 分别对应神经毡、施旺细胞基质和其他组织。

```bash
python wsi.py prior --data-path tissue --weights runs/micro/final.pth --output runs/micro/tissue.joblib
python wsi.py pathvote --data-path dataset --weights runs/micro/final.pth --svm runs/micro/tissue.joblib --id-field 0 --output runs/micro/pathvote.json
```

每次运行 WSI 命令请使用新的输出文件名。JSON 报告包含逐切片预测、类别概率及总体指标。

## 数据集采集与预处理

![data](https://github.com/user-attachments/assets/efadaa36-172e-4d36-85fc-6adbe35390c6)

## 致谢

[Swin-Transformer](https://github.com/microsoft/Swin-Transformer)

[efficient-kan](https://github.com/Blealtan/efficient-kan)

[ConDSeg](https://github.com/Mengqi-Lei/ConDSeg)

[SCKansformer](https://github.com/JustlfC03/SCKansformer)
