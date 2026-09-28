"""Utility functions: metrics, checkpointing, plotting, Grad-CAM-like helpers."""
import os
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)
import matplotlib.pyplot as plt
import seaborn as sns
"""Small reusable utilities for training and evaluation."""
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch


def set_seed(seed: int = 42):
    """Seed Python, NumPy, and PyTorch for repeatable experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic cuDNN kernels are substantially slower for 3D convolutions.
    # Seeds still make data/model initialization repeatable while benchmarking
    # lets cuDNN choose a fast kernel for the fixed video shape.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = torch.cuda.is_available()


def count_parameters(model: torch.nn.Module) -> int:
    """Return the number of trainable parameters in a model."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


class AverageMeter:
    """Track a running average, weighted by the number of examples."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.total = 0.0
        self.count = 0

    def update(self, value: float, amount: int = 1):
        self.total += value * amount
        self.count += amount

    @property
    def average(self) -> float:
        return self.total / max(self.count, 1)


def save_checkpoint(state: dict, path: Path):
    """Create the parent directory and save a complete training checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    print(f"Saved checkpoint: {path}")


def load_checkpoint(path: Path, model: torch.nn.Module):
    """Load model weights while supporting both full and weights-only files."""
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    return checkpoint


def plot_curves(history: dict, path: Path):
    """Save loss and accuracy curves without requiring an interactive backend."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[1].plot(history["train_acc"], label="train")
    axes[1].plot(history["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_confusion_matrix(matrix, classes, path: Path):
    """Save an annotated confusion matrix."""
    figure, axis = plt.subplots(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=classes,
                yticklabels=classes, ax=axis)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
