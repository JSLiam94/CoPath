"""Fit the PathVote tissue prior using three annotated folders under ROOT/train."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.models.checkpoints import load_model
from src.models.cohisnet import Multi_Swin_KANsformer


FORMAT = "CoHisNet.forward_features.v1"
# Columns always represent neuropil, Schwannian stroma and other, respectively.
DEFAULT_ORDER = ("neu", "sch", "other")


def patch_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
    ])


def checkpoint_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def frozen_model(path, device):
    model = load_model(path, device).eval()
    if hasattr(model, "device"):
        model.device = device
    return model.requires_grad_(False)


def feature_width(model):
    if not isinstance(model, Multi_Swin_KANsformer) or not hasattr(model, "variant"):
        raise ValueError("The tissue prior requires a current CoHisNet checkpoint.")
    return model.num_features


def extract(model, images):
    width = feature_width(model)
    features = model.forward_features(images)
    if features.shape != (len(images), width):
        raise ValueError("Unexpected CoHisNet feature shape.")
    return features


def training_data(root, order):
    folder = Path(root) / "train"
    if folder.is_symlink():
        raise ValueError("Use a dedicated tissue training directory.")
    data = datasets.ImageFolder(folder, transform=patch_transform())
    if len(order) != 3 or len(set(order)) != 3 or sorted(order) != data.classes:
        raise ValueError("Specify exactly three training folders in neu/sch/other order.")
    base = folder.resolve()
    if any(base not in Path(path).resolve().parents for path, _ in data.samples):
        raise ValueError("A tissue training sample resolves outside train/.")
    return data


@torch.inference_mode()
def fit(args):
    from joblib import dump
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    data = training_data(args.data_path, args.tissue_classes)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = frozen_model(args.weights, device)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
    features = torch.cat([extract(model, x.to(device)).float().cpu() for x, _ in loader]).numpy()
    labels = np.asarray(data.classes)[data.targets]
    scaler = StandardScaler()
    # The paper specifies three probabilities. Use a probability-enabled SVM
    # on frozen embeddings with all preprocessing fitted on training patches.
    svm = SVC(probability=True, random_state=2026)
    svm.fit(scaler.fit_transform(features), labels)
    bundle = dict(format=FORMAT, checkpoint=checkpoint_digest(args.weights),
                  feature_dim=feature_width(model), order=tuple(args.tissue_classes),
                  scaler=scaler, svm=svm)
    with open(args.output, "xb") as f:
        dump(bundle, f)
    print(f"Fitted tissue prior on {len(data)} training patches, {features.shape[1]} features.")


def tissue_predictor(path, encoder, weights, order=None):
    from joblib import load

    bundle = load(path)
    if not isinstance(bundle, dict) or bundle.get("format") != FORMAT:
        raise ValueError("Incompatible prior. Refit on CoHisNet features with python wsi.py prior.")
    if bundle["checkpoint"] != checkpoint_digest(weights):
        raise ValueError("Use the same frozen CoHisNet checkpoint used to train this prior.")
    svm, scaler = bundle["svm"], bundle["scaler"]
    width = feature_width(encoder)
    if any(n != width for n in (bundle["feature_dim"], scaler.n_features_in_, svm.n_features_in_)):
        raise ValueError("The prior and CoHisNet feature dimensions differ.")
    classes = list(svm.classes_)
    mapping = tuple(bundle["order"])
    if len(set(mapping)) != 3 or sorted(mapping) != sorted(classes):
        raise ValueError("Invalid tissue class mapping in the prior.")
    if order is not None and tuple(order) != mapping:
        raise ValueError("Tissue class order differs from the saved neu/sch/other mapping.")
    columns = [classes.index(c) for c in mapping]

    def predict(features):
        x = np.asarray(features)
        if x.ndim != 2 or x.shape[1] != width or not np.isfinite(x).all():
            raise ValueError("Expected finite CoHisNet embeddings.")
        return svm.predict_proba(scaler.transform(x))[:, columns]

    return predict
