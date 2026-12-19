"""Train skeleton sequence classifiers."""
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from tqdm import tqdm

import matplotlib.pyplot as plt
import seaborn as sns

try:
    from . import config
    from .models import build_model
    from .skeleton_dataset import SkeletonDataset, SlidingWindowSkeletonDataset, get_dataloaders
    from .utils import (AverageMeter, log_trainable_parameters, plot_curves,
                        plot_confusion_matrix, save_checkpoint, set_seed)
except ImportError:
    import config
    from models import build_model
    from skeleton_dataset import SkeletonDataset, SlidingWindowSkeletonDataset, get_dataloaders
    from utils import (AverageMeter, log_trainable_parameters, plot_curves,
                       plot_confusion_matrix, save_checkpoint, set_seed)


def _run_epoch(model, loader, criterion, device, optimizer=None, scaler=None,
               accumulation_steps=1):
    training = optimizer is not None
    model.train(training)
    loss_meter = AverageMeter()
    correct = 0
    total = 0
    optimizer_steps = 0
    iterator = tqdm(loader, desc="train" if training else "val", leave=False)
    for batch_index, batch in enumerate(iterator):
        inputs = batch["input"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        padding_mask = batch["padding_mask"].to(device, non_blocking=True)
        if training and batch_index % accumulation_steps == 0:
            optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(inputs, padding_mask=padding_mask)
            raw_loss = criterion(logits, labels)
            loss = raw_loss / accumulation_steps
        if training:
            scaler.scale(loss).backward()
            is_last_batch = batch_index + 1 == len(loader)
            if (batch_index + 1) % accumulation_steps == 0 or is_last_batch:
                scaler.step(optimizer)
                scaler.update()
                optimizer_steps += 1
        predictions = logits.argmax(dim=1)
        loss_meter.update(raw_loss.item(), inputs.size(0))
        correct += (predictions == labels).sum().item()
        total += inputs.size(0)
        iterator.set_postfix(loss=f"{loss_meter.average:.4f}",
                              acc=f"{correct / max(total, 1):.3f}")
    return loss_meter.average, correct / max(total, 1)


def _overfit_one_batch(model, loader, criterion, device, steps=50):
    """Run a fixed-batch diagnostic for the selected skeleton architecture."""
    model.train()
    batch = next(iter(loader))
    inputs = batch["input"].to(device)
    labels = batch["label"].to(device)
    padding_mask = batch["padding_mask"].to(device)
    optimizer = AdamW(model.parameters(), lr=max(config.LR, 3e-3), weight_decay=0.0)
    print(f"Overfit batch: input={tuple(inputs.shape)} labels={labels.tolist()}")
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs, padding_mask=padding_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        accuracy = (logits.argmax(dim=1) == labels).float().mean().item()
        print(f"overfit step {step:02d}/{steps} | loss {loss.item():.6f} | accuracy {accuracy:.3f}")


def train(model_name: str = "bilstm", data_dir: str = "./processed_data",
          batch_size: int = config.BATCH_SIZE,
          accumulation_steps: int = config.GRADIENT_ACCUMULATION_STEPS,
          exercise_filter: str = config.SKELETON_EXERCISE_FILTER,
          overfit_one_batch: bool = False):
    """Train one skeleton model and return its checkpoint and history."""
    set_seed(config.SEED)

    # Ensure the loader assignment includes the test loader.
    train_loader, val_loader, test_loader, info = get_dataloaders(
        data_dir,
        batch_size=batch_size,
        exercise_filter=exercise_filter,
    )

    device = config.DEVICE
    print(f"Training {model_name} on {device} | exercise_filter={exercise_filter} | "
          f"batch={batch_size} | weight_decay={config.WEIGHT_DECAY}")
    model = build_model(model_name).to(device)

    train_labels = np.asarray([
        record["label"] for record in info["train_records"]
    ])

    present_classes = np.unique(train_labels)
    computed_weights = compute_class_weight(
        class_weight="balanced",
        classes=present_classes,
        y=train_labels,
    )

    class_weights = torch.ones(
        config.NUM_CLASSES,
        dtype=torch.float32,
        device=device,
    )
    class_weights[
        torch.as_tensor(present_classes, dtype=torch.long, device=device)
    ] = torch.as_tensor(
        computed_weights,
        dtype=torch.float32,
        device=device,
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    if overfit_one_batch:
        _overfit_one_batch(model, train_loader, criterion, device)
        return None, {}

    optimizer = AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    stale_epochs = 0
    checkpoint_path = Path(config.CHECKPOINT_DIR) / f"best_{model_name}_skeleton.pth"

    for epoch in range(1, config.EPOCHS + 1):
        started = time.time()
        train_loss, train_acc = _run_epoch(
            model, train_loader, criterion, device, optimizer, scaler, accumulation_steps)
        with torch.no_grad():
            val_loss, val_acc = _run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        for key, value in (("train_loss", train_loss), ("val_loss", val_loss),
                           ("train_acc", train_acc), ("val_acc", val_acc)):
            history[key].append(value)
        print(f"Epoch {epoch:02d}/{config.EPOCHS} | {time.time() - started:.1f}s | "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            stale_epochs = 0
            save_checkpoint({"epoch": epoch, "model_state_dict": model.state_dict(),
                             "optimizer_state_dict": optimizer.state_dict(),
                             "model_name": model_name, "val_loss": val_loss,
                             "val_acc": val_acc, "exercise_filter": exercise_filter},
                            checkpoint_path)
        else:
            stale_epochs += 1
            if stale_epochs >= config.EARLY_STOPPING_PATIENCE:
                print(f"Early stopping after {epoch} epochs.")
                break

    # Evaluation on the test set
    model.eval()
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for batch in test_loader:
            inputs = batch["input"].to(config.DEVICE)
            labels = batch["label"].to(config.DEVICE)
            padding_mask = batch.get("padding_mask")

            if padding_mask is not None:
                padding_mask = padding_mask.to(config.DEVICE)

            logits = model(inputs, padding_mask=padding_mask)
            predictions = logits.argmax(dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    test_accuracy = accuracy_score(all_labels, all_predictions)
    test_precision = precision_score(
        all_labels,
        all_predictions,
        pos_label=1,
        average="binary",
        zero_division=0,
    )
    test_recall = recall_score(
        all_labels,
        all_predictions,
        pos_label=1,
        average="binary",
        zero_division=0,
    )
    test_f1 = f1_score(
        all_labels,
        all_predictions,
        pos_label=1,
        average="binary",
        zero_division=0,
    )

    print("\n===== Bi-LSTM Milestone Results =====")
    print(f"Test Accuracy:  {test_accuracy:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall:    {test_recall:.4f}")
    print(f"Test F1-score:  {test_f1:.4f}")

    output_dir = Path(config.OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Plot Loss Curves
    plot_curves(
        history,
        output_dir / "milestone_loss_curve.png"
    )

    # 2. Calculate the 2x2 grid FIRST
    conf_matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    )

    # 3. Pass the 2x2 grid to the plotter
    plot_confusion_matrix(
        conf_matrix,
        path=output_dir / "milestone_confusion_matrix.png"
    )

    print(f"Saved: {output_dir / 'milestone_loss_curve.png'}")
    print(f"Saved: {output_dir / 'milestone_confusion_matrix.png'}")

    return checkpoint_path, history


def cross_validate(model_names, data_dir: str = "./processed_data",
                   batch_size: int = config.BATCH_SIZE,
                   exercise_filter: str = config.SKELETON_EXERCISE_FILTER,
                   folds: int = 5):
    """Benchmark models with subject-disjoint cross-validation and save plots."""
    records = SkeletonDataset(data_dir, exercise_filter=exercise_filter).records
    groups = np.asarray([record["subject"] for record in records])
    if len(np.unique(groups)) < folds:
        raise ValueError(f"Need at least {folds} unique subjects for K-fold validation")
    indices = np.arange(len(records))
    splitter = GroupKFold(n_splits=folds)
    all_results = {}
    for model_name in model_names:
        fold_metrics = []
        all_truth, all_predictions, all_probabilities = [], [], []
        print(f"\n=== 5-fold cross-validation: {model_name} ===")
        for fold, (train_idx, test_idx) in enumerate(
            splitter.split(indices, groups=groups), start=1
        ):
            set_seed(config.SEED + fold)
            train_records = [records[i] for i in train_idx]
            test_records = [records[i] for i in test_idx]
            train_dataset = SkeletonDataset(data_dir, records=train_records, augment=True)
            test_dataset = SkeletonDataset(data_dir, records=test_records, augment=False)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                      num_workers=config.NUM_WORKERS,
                                      pin_memory=config.PIN_MEMORY)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                                     num_workers=config.NUM_WORKERS,
                                     pin_memory=config.PIN_MEMORY)
            labels = np.array([record["label"] for record in train_records])
            print(f"Fold {fold} label counts: Good={(labels == 0).sum()}, "
                  f"Bad={(labels == 1).sum()}")
            if set(labels.tolist()) != {0, 1}:
                raise ValueError("Every training fold must contain Good=0 and Bad=1")
            counts = np.bincount(labels, minlength=config.NUM_CLASSES).astype(np.float32)
            weights = counts.sum() / np.maximum(counts, 1.0)
            weights = torch.tensor(weights / weights.mean(), dtype=torch.float32)
            model = build_model(model_name).to(config.DEVICE)
            log_trainable_parameters(model, f"{model_name} fold {fold}")
            criterion = nn.CrossEntropyLoss(weight=weights.to(config.DEVICE))
            optimizer = AdamW(model.parameters(), lr=config.LR,
                              weight_decay=config.WEIGHT_DECAY)
            scaler = torch.amp.GradScaler("cuda", enabled=config.DEVICE.type == "cuda")
            for _ in range(config.EPOCHS):
                _run_epoch(model, train_loader, criterion, config.DEVICE,
                            optimizer, scaler, config.GRADIENT_ACCUMULATION_STEPS)
            model.eval()
            truth, predictions, probabilities = [], [], []
            with torch.no_grad():
                for batch in test_loader:
                    inputs = batch["input"].to(config.DEVICE)
                    mask = batch["padding_mask"].to(config.DEVICE)
                    logits = model(inputs, padding_mask=mask)
                    prediction = logits.argmax(dim=1)
                    probability = torch.softmax(logits, dim=1)[:, 1]
                    truth.extend(batch["label"].tolist())
                    predictions.extend(prediction.cpu().tolist())
                    probabilities.extend(probability.cpu().tolist())
            all_truth.extend(truth)
            all_predictions.extend(predictions)
            all_probabilities.extend(probabilities)
            metrics = {
                "accuracy": accuracy_score(truth, predictions),
                "precision": precision_score(truth, predictions, pos_label=1,
                                               average="binary", zero_division=0),
                "recall": recall_score(truth, predictions, pos_label=1,
                                         average="binary", zero_division=0),
                "f1": f1_score(truth, predictions, pos_label=1,
                                average="binary", zero_division=0),
            }
            fold_metrics.append(metrics)
            train_subjects = {record["subject"] for record in train_records}
            test_subjects = {record["subject"] for record in test_records}
            if train_subjects & test_subjects:
                raise RuntimeError("Subject leakage detected between train and test folds")
            print(f"Fold {fold}/{folds}: " + " | ".join(
                f"{key}={value:.4f}" for key, value in metrics.items()))
        summary = {}
        for key in fold_metrics[0]:
            values = np.array([metrics[key] for metrics in fold_metrics])
            summary[key] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}
            print(f"{key}: {summary[key]['mean']:.4f} +/- {summary[key]['std']:.4f}")
        _save_cv_plots(
            all_truth, all_predictions, all_probabilities,
            Path(config.OUTPUT_DIR), model_name,
        )
        all_results[model_name] = summary
    return all_results


def _save_cv_plots(truth, predictions, probabilities, output_dir, model_name):
    """Save confusion-matrix and ROC plots from all held-out fold predictions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(truth, predictions, labels=[0, 1])
    matrix_path = output_dir / "confusion_matrix.png"
    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Good", "Bad"], yticklabels=["Good", "Bad"])
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Transformer Confusion Matrix")
    plt.tight_layout()
    plt.savefig(matrix_path, dpi=200)
    plt.close()

    false_positive_rate, true_positive_rate, _ = roc_curve(
        truth, probabilities, pos_label=1)
    score = auc(false_positive_rate, true_positive_rate)
    roc_path = output_dir / "roc_curve.png"
    plt.figure(figsize=(6, 5))
    plt.plot(false_positive_rate, true_positive_rate,
             label=f"{model_name} (AUC = {score:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("5-fold ROC curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(roc_path, dpi=200)
    plt.close()
    print(f"Saved: {matrix_path}")
    print(f"Saved: {roc_path} (AUC={score:.4f})")


if __name__ == "__main__":
    print("Starting single training run to generate milestone plots...")
    train(model_name="bilstm")