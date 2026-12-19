"""Report GroupKFold sizes, paired model F1 scores, and a paired t-test."""
from pathlib import Path

import numpy as np
import torch
from scipy.stats import ttest_rel
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

try:
    from . import config
    from .models import build_model
    from .skeleton_dataset import SkeletonDataset
    from .train import _run_epoch, _save_cv_plots
    from .utils import set_seed
except ImportError:
    import config
    from models import build_model
    from skeleton_dataset import SkeletonDataset
    from train import _run_epoch, _save_cv_plots
    from utils import set_seed


def run_model(model_name, records, groups, data_dir, batch_size, splitter):
    fold_f1 = []
    final_truth, final_predictions, final_probabilities = [], [], []
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(np.arange(len(records)), groups=groups), start=1
    ):
        set_seed(config.SEED + fold)
        train_records = [records[index] for index in train_idx]
        test_records = [records[index] for index in test_idx]
        print(f"{model_name} fold {fold}: train={len(train_records)} validation={len(test_records)}")
        train_dataset = SkeletonDataset(data_dir, records=train_records, augment=True)
        test_dataset = SkeletonDataset(data_dir, records=test_records, augment=False)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                  num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                                 num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY)
        labels = np.asarray([record["label"] for record in train_records])
        counts = np.bincount(labels, minlength=config.NUM_CLASSES).astype(np.float32)
        weights = counts.sum() / np.maximum(counts, 1.0)
        weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=config.DEVICE)
        model = build_model(model_name).to(config.DEVICE)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
        scaler = torch.amp.GradScaler("cuda", enabled=config.DEVICE.type == "cuda")
        for _ in range(config.EPOCHS):
            _run_epoch(model, train_loader, criterion, config.DEVICE, optimizer, scaler,
                        config.GRADIENT_ACCUMULATION_STEPS)
        model.eval()
        truth, predictions, probabilities = [], [], []
        with torch.no_grad():
            for batch in test_loader:
                inputs = batch["input"].to(config.DEVICE)
                mask = batch["padding_mask"].to(config.DEVICE)
                logits = model(inputs, padding_mask=mask)
                truth.extend(batch["label"].tolist())
                predictions.extend(logits.argmax(dim=1).cpu().tolist())
                probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
        fold_f1.append(f1_score(truth, predictions, pos_label=1, average="binary", zero_division=0))
        print(f"{model_name} fold {fold} F1={fold_f1[-1]:.12f}")
        if model_name == "transformer":
            final_truth.extend(truth)
            final_predictions.extend(predictions)
            final_probabilities.extend(probabilities)
    if model_name == "transformer":
        _save_cv_plots(final_truth, final_predictions, final_probabilities,
                       Path(config.OUTPUT_DIR), model_name)
    return np.asarray(fold_f1, dtype=np.float64)


def main():
    data_dir = Path("./segmented_data")
    batch_size = 64
    records = SkeletonDataset(data_dir, exercise_filter="squat").records
    groups = np.asarray([record["subject"] for record in records])
    splitter = GroupKFold(n_splits=5)
    print(f"Unique subjects: {len(np.unique(groups))}")
    first_train, first_validation = next(splitter.split(np.arange(len(records)), groups=groups))
    print(f"Typical Fold 1 samples: train={len(first_train)} validation={len(first_validation)}")
    bilstm_f1 = run_model("bilstm", records, groups, data_dir, batch_size, splitter)
    transformer_f1 = run_model("transformer", records, groups, data_dir, batch_size, splitter)
    statistic, p_value = ttest_rel(bilstm_f1, transformer_f1)
    print(f"BiLSTM F1 scores: {np.array2string(bilstm_f1, precision=15)}")
    print(f"SeqTransformer F1 scores: {np.array2string(transformer_f1, precision=15)}")
    print(f"Paired t-statistic: {statistic:.15f}")
    print(f"Paired t-test p-value: {p_value:.15f}")


if __name__ == "__main__":
    main()
