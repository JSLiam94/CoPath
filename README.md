# CoPath

[English](README.md) · [中文](README_zh.md)

## Paper

[Towards Accurate and Interpretable Neuroblastoma Diagnosis via Contrastive Multi-scale Pathological Image Analysis](https://arxiv.org/abs/2504.13754) · [Supplementary material](Supp/Supplementary%20Material.pdf)

## Repository structure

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

- [train.py](train.py) trains CoHisNet on labeled patches.
- [val.py](val.py) evaluates a saved checkpoint on individual patches.
- [wsi.py](wsi.py) fits a tissue classifier and runs hard voting or PathVote.

## Setup

Run the commands from the repository root.

```bash
conda create -n CoHisNet python=3.8.20
conda activate CoHisNet
python -m pip install -r requirements.txt
```

## Data layout

Prepare patient-disjoint training and test sets with the same class folders. The five-class example below uses pre-extracted patches. Only PathVote requires the separate tissue annotations.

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

For WSI evaluation, `--id-field 0` takes the first underscore-separated field of each filename as the slide ID. Both patches above belong to `S001`. Each ID must identify one slide with one label.

## Patch classification

![CoHisNet](https://github.com/user-attachments/assets/24950147-6ba7-42ff-89e0-6ed6fc3d0bba)

### Train CoHisNet

```bash
python train.py --data-path dataset --variant micro --num-classes 5 --output-dir runs/micro
```

### Evaluate patches

```bash
python val.py --data-path dataset --weights runs/micro/final.pth
```

This evaluates `dataset/test/` and appends the metrics and confusion matrix to `runs/micro/final.test.txt`.

## Whole-slide classification

![wsi-vote](https://github.com/user-attachments/assets/887e57d7-6720-4c65-b500-1ac72b4ff05f)

### Hard voting

```bash
python wsi.py hard --data-path dataset --weights runs/micro/final.pth --id-field 0 --output runs/micro/hard.json
```

### PathVote

First fit an SVM on frozen CoHisNet features from the three tissue classes. Use the same checkpoint for PathVote. The folders `neu`, `sch` and `other` represent neuropil, Schwannian stroma and other tissues, respectively.

```bash
python wsi.py prior --data-path tissue --weights runs/micro/final.pth --output runs/micro/tissue.joblib
python wsi.py pathvote --data-path dataset --weights runs/micro/final.pth --svm runs/micro/tissue.joblib --id-field 0 --output runs/micro/pathvote.json
```

Use new output filenames for each WSI run. The JSON reports include per-slide predictions, class probabilities and aggregate metrics.

## Dataset preparation

![data](https://github.com/user-attachments/assets/efadaa36-172e-4d36-85fc-6adbe35390c6)

## Acknowledgments

[Swin-Transformer](https://github.com/microsoft/Swin-Transformer)

[efficient-kan](https://github.com/Blealtan/efficient-kan)

[ConDSeg](https://github.com/Mengqi-Lei/ConDSeg)

[SCKansformer](https://github.com/JustlfC03/SCKansformer)
