"""Evaluate a single, previously frozen classifier. Never fit or save a model here."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.models.checkpoints import load_model
from src.engine.loops import evaluate_confusion_matrix


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.weights, device).eval()
    if hasattr(model, "device"):
        model.device = device
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    data = datasets.ImageFolder(Path(args.data_path) / "test", transform=transform)
    if getattr(model, "training_classes", data.classes) != data.classes:
        raise ValueError("Class order differs from the checkpoint.")
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda")
    report = Path(args.weights).with_suffix(".test.txt")
    return evaluate_confusion_matrix(model, loader, device, getattr(model, "training_epoch", 0), report, split="test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--weights", required=True, help="Trusted, fixed full-model checkpoint")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    main(parser.parse_args())
