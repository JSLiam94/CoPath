"""Fixed-budget training. Only ROOT/train is opened by this entry point."""

import argparse
from pathlib import Path

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.models.checkpoints import load_model
from src.models.cohisnet import multi_swin_kan_micro_patch4_window7_224 as create_model
from src.engine.loops import resolve_precision, train_one_epoch


def main(args):
    if args.epochs < 1 or args.start_epoch < 0:
        raise ValueError(
            "Specify a positive training budget and nonnegative start epoch."
        )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    precision = resolve_precision(device, args.precision)
    scaler = torch.amp.GradScaler(enabled=precision == "fp16")
    print(f"Training on {device} with {precision}")
    root = Path(args.data_path) / "train"
    if root.is_symlink():
        raise ValueError("Use a dedicated training directory, not a split alias.")
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    dataset = datasets.ImageFolder(root, transform=transform)
    if len(dataset.classes) != args.num_classes:
        raise ValueError(
            f"Found {len(dataset.classes)} classes in train/, expected {args.num_classes}."
        )
    base = root.resolve()
    if any(base not in Path(f).resolve().parents for f, _ in dataset.samples):
        raise ValueError("A training sample resolves outside train/.")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    out = Path(args.output_dir)
    out.mkdir(exist_ok=True, parents=True)
    print(dataset.class_to_idx)
    if args.weights:
        model = load_model(args.weights, device)
        if hasattr(model, "device"):
            model.device = device
        if getattr(model, "training_classes", dataset.classes) != dataset.classes:
            raise ValueError("Initial checkpoint class order differs from train/.")
    else:
        variant = getattr(args, "variant", "micro")
        from src.models.cohisnet import (
            multi_swin_kan_mini_patch4_window7_224,
            multi_swin_kan_tiny_patch4_window7_224,
        )

        factory = {
            "micro": create_model,
            "mini": multi_swin_kan_mini_patch4_window7_224,
            "tiny": multi_swin_kan_tiny_patch4_window7_224,
        }[variant]
        model = factory(num_classes=args.num_classes, device=device).to(device)
    model.training_classes = dataset.classes
    if args.freeze_layers:
        for name, param in model.named_parameters():
            param.requires_grad_("head" in name)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-3)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.start_epoch + args.epochs, eta_min=1e-5)
    if args.start_epoch:
        scheduler.step(args.start_epoch)
    for epoch in range(args.start_epoch, args.start_epoch + args.epochs):
        lr = optimizer.param_groups[0]["lr"]
        loss, acc = train_one_epoch(model, optimizer, loader, device, epoch,
                                    precision=precision, scaler=scaler)
        scheduler.step()
        with (out / "train.log").open("a", encoding="utf8") as log:
            print(f"epoch={epoch} lr={lr} train_loss={loss} train_acc={acc} precision={precision}", file=log)
    model.training_epoch = epoch + 1
    torch.save(model, out / "final.pth")
    print(f"Completed {args.epochs} epochs. Saved {out / 'final.pth'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_classes", "--num-classes", type=int, default=5)
    parser.add_argument("--variant", choices=("micro", "mini", "tiny"), default="micro")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--data-path", required=True)
    parser.add_argument(
        "--output-dir", default="multi_swin_kan_micro_patch4_window7_224"
    )
    parser.add_argument(
        "--weights",
        default="",
        help="Trusted initial model, e.g. a training-only checkpoint",
    )
    parser.add_argument("--start_epoch", type=int, default=0)
    parser.add_argument("--freeze-layers", action="store_true")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto",
                        help="Auto selects native BF16 or FP16 on CUDA and FP32 on CPU.")
    parser.add_argument("--device", default="cuda:0")
    main(parser.parse_args())
