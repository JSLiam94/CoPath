"""Evaluate one frozen patch classifier. Voting never receives diagnostic labels."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from ..engine.metrics import kappa_scores
from .pathvote import PathVoteConfig, pathvote
from .tissue_prior import checkpoint_digest, extract, frozen_model, patch_transform, tissue_predictor


def read_config(file):
    params = json.loads(Path(file).read_text(encoding="utf8"))
    if isinstance(params, dict) and "config" in params:
        params = params["config"]
    if not isinstance(params, dict) or set(params) != {"top_pct", "min_conf", "rho", "lambda", "tau", "eta"}:
        raise ValueError("Specify exactly top_pct, min_conf, rho, lambda, tau and eta.")
    if any(type(value) not in (int, float) for value in params.values()):
        raise ValueError("PathVote parameters must be numeric.")
    params["lambda_"] = params.pop("lambda")
    return PathVoteConfig(**params)


def group_samples(samples, field):
    groups, labels = defaultdict(list), {}
    for idx, (file, label) in enumerate(samples):
        parts = Path(file).stem.split("_")
        if field < 0 or field >= len(parts) or not parts[field]:
            raise ValueError(f"Missing WSI identifier in {file}")
        group = parts[field]
        if labels.setdefault(group, label) != label:
            raise ValueError(f"Conflicting labels for WSI {group}. Check --id-field.")
        groups[group].append(idx)
    return groups, labels


@torch.inference_mode()
def run(args):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 f1_score, roc_auc_score)
    cfg = read_config(args.config) if args.method == "pathvote" else None
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = frozen_model(args.weights, device)
    encoder = None
    if args.method != "hard":
        weights = getattr(args, "prior_weights", None) or args.weights
        encoder = model if Path(weights).samefile(args.weights) else frozen_model(weights, device)
        prior = tissue_predictor(args.svm, encoder, weights, args.tissue_classes)
    data = datasets.ImageFolder(Path(args.data_path) / "test", transform=patch_transform())
    if getattr(model, "training_classes", data.classes) != data.classes:
        raise ValueError("Class order differs from the checkpoint.")
    groups, labels = group_samples(data.samples, args.id_field)
    # Visit each slide contiguously and retain only its patch features.
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive.")
    sampler = (indices[i:i + args.batch_size] for indices in groups.values()
               for i in range(0, len(indices), args.batch_size))
    loader = DataLoader(data, batch_sampler=sampler, num_workers=args.num_workers)
    batches = iter(loader)
    rows = []
    for slide, indices in groups.items():
        logits, features = [], []
        for _ in range(0, len(indices), args.batch_size):
            images = next(batches)[0].to(device)
            if encoder is None:
                output = model(images)
            else:
                embedding = extract(encoder, images)
                output = model.head(embedding) if encoder is model else model(images)
                features.append(embedding.float().cpu())
            logits.append(output.cpu())
        z = torch.cat(logits).double().numpy()
        if z.shape != (len(indices), len(data.classes)) or not np.isfinite(z).all():
            raise ValueError("Patch logits do not match the test data.")
        if encoder is not None:
            vectors = torch.cat(features).numpy()

            def tissue(selected):
                return prior(vectors[selected])

        used = len(z)
        if args.method == "hard":
            votes = z.argmax(axis=1)
            pred = int(Counter(votes).most_common(1)[0][0])
            prob = np.bincount(votes, minlength=z.shape[1]) / len(z)
        else:
            try:
                result = pathvote(z, tissue, cfg)
            except ValueError as exc:
                raise ValueError(f"WSI {slide}: {exc}") from exc
            prob, pred = result["probabilities"], result["prediction"]
            used = len(result["selected"])
        rows.append(dict(slide=slide, patches=len(z), used=used, probabilities=prob.tolist(),
                         prediction=pred, truth=int(labels[slide])))
    y = [r["truth"] for r in rows]
    pred = [r["prediction"] for r in rows]
    p = np.array([r["probabilities"] for r in rows])
    auc = None
    if len(set(y)) == p.shape[1] and p.shape[1] >= 2:
        auc = float(roc_auc_score(y, p[:, 1] if p.shape[1] == 2 else p,
                                  multi_class="ovr", average="macro"))
    kappa, quadratic = kappa_scores(y, pred)
    metrics = dict(ACC=float(accuracy_score(y, pred)), BACC=float(balanced_accuracy_score(y, pred)),
                   Kappa=kappa, Kappa_quadratic=quadratic, Macro_F1=float(f1_score(y, pred, average="macro")),
                   Weighted_F1=float(f1_score(y, pred, average="weighted")), AUROC=auc)
    metrics = {k: v if v is None or np.isfinite(v) else None for k, v in metrics.items()}
    print(metrics)
    if args.output:
        config = None
        artifacts = {"classifier_sha256": checkpoint_digest(args.weights)}
        if cfg is not None:
            config = dict(vars(cfg))
            config["lambda"] = config.pop("lambda_")
        if encoder is not None:
            artifacts.update(encoder_sha256=checkpoint_digest(weights),
                             prior_sha256=checkpoint_digest(args.svm),
                             feature_dim=encoder.num_features)
        report = dict(settings=vars(args), config=config, classes=data.classes,
                      artifacts=artifacts, slides=rows, metrics=metrics)
        with open(args.output, "x", encoding="utf8") as f:
            json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
    return rows
