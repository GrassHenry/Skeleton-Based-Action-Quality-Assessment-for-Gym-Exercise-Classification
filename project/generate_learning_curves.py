"""Print architecture tables and generate representative Fold 1 curves."""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

try:
    from . import config
    from .models import build_model
    from .skeleton_dataset import SkeletonDataset
    from .train import _run_epoch
    from .utils import plot_curves, set_seed
except ImportError:
    import config
    from models import build_model
    from skeleton_dataset import SkeletonDataset
    from train import _run_epoch
    from utils import plot_curves, set_seed



def _parameter_count(module):
    return sum(parameter.numel() for parameter in module.parameters())


def print_architecture_tables():
    print("\nCNNLSTM architecture")
    cnn_rows = [
        ("Input", "(B, 160, 136)", "(B, 136, 160)", 0),
        ("LayerNorm", "(B, 160, 136)", "(B, 160, 136)", 272),
        ("Conv1d(136 -> 16, k=3)", "(B, 136, 160)", "(B, 16, 160)", 6544),
        ("BatchNorm1d(16)", "(B, 16, 160)", "(B, 16, 160)", 32),
        ("GELU + Dropout", "(B, 16, 160)", "(B, 16, 160)", 0),
        ("Conv1d(16 -> 32, k=3)", "(B, 16, 160)", "(B, 32, 160)", 1568),
        ("BatchNorm1d(32)", "(B, 32, 160)", "(B, 32, 160)", 64),
        ("GELU + Dropout", "(B, 32, 160)", "(B, 32, 160)", 0),
        ("BiLSTM(32 -> 16)", "(B, 160, 32)", "(B, 160, 32)", 6400),
        ("Last valid timestep", "(B, 160, 32)", "(B, 32)", 0),
        ("LayerNorm(32)", "(B, 32)", "(B, 32)", 64),
        ("Dropout", "(B, 32)", "(B, 32)", 0),
        ("Linear(32 -> 2)", "(B, 32)", "(B, 2)", 66),
    ]
    _print_rows(cnn_rows, 15010)

    print("\nSeqTransformer architecture")
    transformer_rows = [
        ("Input", "(B, 160, 136)", "(B, 160, 136)", 0),
        ("LayerNorm(136)", "(B, 160, 136)", "(B, 160, 136)", 272),
        ("Linear(136 -> 32) + GELU", "(B, 160, 136)", "(B, 160, 32)", 4384),
        ("Learned positional embedding", "(B, 160, 32)", "(B, 160, 32)", 5120),
        ("TransformerEncoderLayer: LayerNorm", "(B, 160, 32)", "(B, 160, 32)", 64),
        ("MultiheadAttention(2 heads)", "(B, 160, 32)", "(B, 160, 32)", 4224),
        ("Feed-forward 32 -> 128 -> 32", "(B, 160, 32)", "(B, 160, 32)", 8352),
        ("TransformerEncoderLayer: LayerNorm", "(B, 160, 32)", "(B, 160, 32)", 64),
        ("Masked mean pooling", "(B, 160, 32)", "(B, 32)", 0),
        ("LayerNorm(32)", "(B, 32)", "(B, 32)", 64),
        ("Dropout", "(B, 32)", "(B, 32)", 0),
        ("Linear(32 -> 2)", "(B, 32)", "(B, 2)", 66),
    ]
    _print_rows(transformer_rows, 22610)


def _print_rows(rows, expected_total):
    print(f"{'Layer':<36} {'Input':<18} {'Output':<18} Parameters")
    print("-" * 88)
    total = 0
    for name, input_shape, output_shape, parameters in rows:
        print(f"{name:<36} {input_shape:<18} {output_shape:<18} {parameters:,}")
        total += parameters
    print(f"Total trainable parameters: {total:,} (expected {expected_total:,})")


def _fold_loaders(data_dir, batch_size):
    records = SkeletonDataset(data_dir, exercise_filter="squat").records
    groups = np.asarray([record["subject"] for record in records])
    train_indices, validation_indices = next(
        GroupKFold(n_splits=5).split(np.arange(len(records)), groups=groups)
    )
    train_records = [records[index] for index in train_indices]
    validation_records = [records[index] for index in validation_indices]
    train_dataset = SkeletonDataset(data_dir, records=train_records, augment=True)
    validation_dataset = SkeletonDataset(data_dir, records=validation_records, augment=False)
    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                   num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY),
        DataLoader(validation_dataset, batch_size=batch_size, shuffle=False,
                   num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY),
        np.asarray([record["label"] for record in train_records]),
    )


def train_fold(model_name, data_dir, output_dir, batch_size):
    set_seed(config.SEED)
    train_loader, validation_loader, labels = _fold_loaders(data_dir, batch_size)
    model = build_model(model_name).to(config.DEVICE)
    counts = np.bincount(labels, minlength=config.NUM_CLASSES).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=config.DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=config.DEVICE.type == "cuda")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print(f"\n{model_name} Fold 1 training ({config.EPOCHS} epochs)")
    for epoch in range(1, config.EPOCHS + 1):
        train_loss, train_acc = _run_epoch(
            model, train_loader, criterion, config.DEVICE, optimizer, scaler,
            config.GRADIENT_ACCUMULATION_STEPS,
        )
        with torch.no_grad():
            val_loss, val_acc = _run_epoch(model, validation_loader, criterion, config.DEVICE)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch:02d}/{config.EPOCHS} | train loss={train_loss:.4f} "
              f"train acc={train_acc:.4f} | val loss={val_loss:.4f} val acc={val_acc:.4f}")

    output_path = Path(output_dir) / (
        "cnnlstm_loss_curve.png" if model_name == "cnn_lstm"
        else "transformer_loss_curve.png"
    )
    plot_curves(history, output_path, title=model_name)
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./segmented_data")
    parser.add_argument("--output_dir", default="./outputs")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()
    print_architecture_tables()
    train_fold("cnn_lstm", args.data_dir, args.output_dir, args.batch_size)
    train_fold("transformer", args.data_dir, args.output_dir, args.batch_size)


if __name__ == "__main__":
    main()
