"""Load a trusted, full-model CoPath checkpoint."""
import torch


def load_model(path, device):
    return torch.load(path, map_location=device, weights_only=False).to(device)
