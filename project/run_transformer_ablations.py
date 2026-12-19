"""Run comparable single-fold SeqTransformer ablations."""
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

try:
    from . import config
    from .models import SeqTransformer
    from .skeleton_dataset import SkeletonDataset
    from .train import _run_epoch
    from .utils import count_parameters, set_seed
except ImportError:
    import config
    from models import SeqTransformer
    from skeleton_dataset import SkeletonDataset
    from train import _run_epoch
    from utils import count_parameters, set_seed


class PrunedSkeletonDataset(SkeletonDataset):
    """Keep the first nine landmarks, yielding 36 coordinate features."""

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["input"] = item["input"][:, :36]
        return item


def shifted_batch(inputs, masks, shift):
    shifted_inputs = torch.zeros_like(inputs)
    shifted_masks = torch.ones_like(masks)
    if shift > 0:
        shifted_inputs[:, shift:] = inputs[:, :-shift]
        shifted_masks[:, shift:] = masks[:, :-shift]
    elif shift < 0:
        shifted_inputs[:, :shift] = inputs[:, -shift:]
        shifted_masks[:, :shift] = masks[:, -shift:]
    else:
        shifted_inputs = inputs
        shifted_masks = masks
    return shifted_inputs, shifted_masks


def evaluate(model, loader, device, use_tta=False):
    model.eval()
    truth, predictions = [], []
    with torch.no_grad():
        for batch in loader:
            inputs = batch["input"].to(device)
            masks = batch["padding_mask"].to(device)
            if use_tta:
                logits = []
                for shift in (0, -2, -1, 1, 2):
                    augmented_inputs, augmented_masks = shifted_batch(inputs, masks, shift)
                    logits.append(model(augmented_inputs, padding_mask=augmented_masks))
                output = torch.stack(logits).mean(dim=0)
            else:
                output = model(inputs, padding_mask=masks)
            truth.extend(batch["label"].tolist())
            predictions.extend(output.argmax(dim=1).cpu().tolist())
    return {
        "accuracy": accuracy_score(truth, predictions),
        "f1": f1_score(truth, predictions, pos_label=1, average="binary", zero_division=0),
    }


def run_condition(name, data_dir, train_records, validation_records, input_size=136,
                  pooling="mean", use_tta=False, label_smoothing=0.0):
    set_seed(config.SEED + 1)
    dataset_class = PrunedSkeletonDataset if input_size == 36 else SkeletonDataset
    train_dataset = dataset_class(data_dir, records=train_records, augment=True)
    validation_dataset = dataset_class(data_dir, records=validation_records, augment=False)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True,
                              num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY)
    validation_loader = DataLoader(validation_dataset, batch_size=64, shuffle=False,
                                   num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY)
    labels = np.asarray([record["label"] for record in train_records])
    counts = np.bincount(labels, minlength=config.NUM_CLASSES).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=config.DEVICE)
    model = SeqTransformer(input_size=input_size, pooling=pooling).to(config.DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)
    optimizer = AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=config.DEVICE.type == "cuda")
    print(f"\n{name}: parameters={count_parameters(model):,}")
    for epoch in range(config.EPOCHS):
        _run_epoch(model, train_loader, criterion, config.DEVICE, optimizer, scaler,
                   config.GRADIENT_ACCUMULATION_STEPS)
    metrics = evaluate(model, validation_loader, config.DEVICE, use_tta=use_tta)
    print(f"{name}: accuracy={metrics['accuracy']:.12f} f1={metrics['f1']:.12f}")
    return metrics


def main():
    data_dir = Path("./segmented_data")
    records = SkeletonDataset(data_dir, exercise_filter="squat").records
    groups = np.asarray([record["subject"] for record in records])
    train_idx, validation_idx = next(
        GroupKFold(n_splits=5).split(np.arange(len(records)), groups=groups)
    )
    train_records = [records[index] for index in train_idx]
    validation_records = [records[index] for index in validation_idx]
    print(f"Fold 1: train={len(train_records)} validation={len(validation_records)}")
    conditions = [
        ("baseline_mean_136", 136, "mean", False, 0.0),
        ("feature_pruning_36", 36, "mean", False, 0.0),
        ("max_pooling_136", 136, "max", False, 0.0),
        ("temporal_tta_136", 136, "mean", True, 0.0),
        ("label_smoothing_136", 136, "mean", False, 0.1),
    ]
    for condition in conditions:
        run_condition(condition[0], data_dir, train_records, validation_records,
                      input_size=condition[1], pooling=condition[2],
                      use_tta=condition[3], label_smoothing=condition[4])


if __name__ == "__main__":
    main()
