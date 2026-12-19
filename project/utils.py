"""Shared utilities for skeleton model training and report generation."""
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix


def set_seed(seed: int = 42):
    """Seed Python, NumPy, and PyTorch while allowing fast CUDA kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters()
               if parameter.requires_grad)


def log_trainable_parameters(model: torch.nn.Module, name: str = "model") -> int:
    """Print and return the exact number of trainable parameters."""
    total = count_parameters(model)
    print(f"{name} trainable parameters: {total:,}")
    return total


class AverageMeter:
    """Track a running average weighted by example count."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.total = 0.0
        self.count = 0

    def update(self, value: float, amount: int = 1):
        self.total += value * amount
        self.count += amount

    @property
    def average(self):
        return self.total / max(self.count, 1)


def save_checkpoint(state: dict, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    print(f"Saved checkpoint: {path}")


def load_checkpoint(path: Path, model: torch.nn.Module):
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    return checkpoint


def plot_curves(history: dict, path: Path, title: str = "Training and Validation"):
    """Plot and save training and validation loss and accuracy curves."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history["train_loss"], label="Training Loss")
    axes[0].plot(history["val_loss"], label="Validation Loss")
    axes[0].set_title(f"{title} Loss")
    axes[0].set_ylabel("Loss")

    axes[1].plot(history["train_acc"], label="Training Accuracy")
    axes[1].plot(history["val_acc"], label="Validation Accuracy")
    axes[1].set_title(f"{title} Accuracy")
    axes[1].set_ylabel("Accuracy")

    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.legend()
        axis.grid(True, alpha=0.3)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300)
    plt.close(figure)

def plot_confusion_matrix(matrix, path, title="Confusion Matrix"):
    """Plot and save a confusion matrix heatmap."""
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Good", "Bad"],
        yticklabels=["Good", "Bad"],
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(title)
    plt.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=300)
    plt.close()
