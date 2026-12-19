"""Evaluate skeleton models and save proposal-report figures."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

try:
    from . import config
    from .models import build_model
    from .skeleton_dataset import get_dataloaders
    from .utils import load_checkpoint, plot_confusion_matrix
except ImportError:
    import config
    from models import build_model
    from skeleton_dataset import get_dataloaders
    from utils import load_checkpoint, plot_confusion_matrix


def evaluate(model_name: str, data_dir: str = "./processed_data",
             checkpoint_path: str = None, batch_size: int = config.BATCH_SIZE,
             exercise_filter: str = config.SKELETON_EXERCISE_FILTER):
    """Print required metrics and save confusion/error plots for the test split."""
    _, _, test_loader, _ = get_dataloaders(
        data_dir, batch_size=batch_size, exercise_filter=exercise_filter)
    model = build_model(model_name).to(config.DEVICE)
    checkpoint = Path(checkpoint_path or (
        config.CHECKPOINT_DIR / f"best_{model_name}_skeleton.pth"))
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    load_checkpoint(checkpoint, model)
    model.eval()
    labels, predictions, exercises, errors = [], [], [], []
    with torch.no_grad():
        for batch in test_loader:
            inputs = batch["input"]
            padding_mask = batch["padding_mask"].to(config.DEVICE)
            logits = model(inputs.to(config.DEVICE), padding_mask=padding_mask)
            predicted = logits.argmax(dim=1).cpu().tolist()
            actual = batch["label"].tolist()
            labels.extend(actual)
            predictions.extend(predicted)
            exercises.extend(batch["exercise"])
            for index, (truth, guess) in enumerate(zip(actual, predicted)):
                if truth != guess and len(errors) < 16:
                    errors.append((inputs[index], truth, guess,
                                   batch["exercise"][index], batch["subject"][index]))

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1], average="weighted", zero_division=0)
    accuracy = accuracy_score(labels, predictions)
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test precision: {precision:.4f}")
    print(f"Test recall: {recall:.4f}")
    print(f"Test F1-score: {f1:.4f}")
    print(classification_report(labels, predictions, labels=[0, 1],
                                target_names=config.CLASS_NAMES, zero_division=0))

    output_dir = Path(config.OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    plot_confusion_matrix(
        matrix, config.CLASS_NAMES,
        output_dir / f"confusion_{model_name}_skeleton.png")
    print("Per-exercise accuracy:")
    for exercise in sorted(set(exercises)):
        selected = [i for i, name in enumerate(exercises) if name == exercise]
        score = accuracy_score([labels[i] for i in selected],
                               [predictions[i] for i in selected])
        print(f"  {exercise}: {score:.4f} ({len(selected)} samples)")
    _plot_errors(errors, output_dir / f"errors_{model_name}_skeleton.png")
    return {"accuracy": accuracy, "precision": precision, "recall": recall,
            "f1": f1, "confusion_matrix": matrix}


def _plot_errors(errors, path: Path):
    if not errors:
        return
    columns = 4
    rows = (len(errors) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(12, 3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, (sequence, truth, guess, exercise, subject) in zip(axes, errors):
        points = sequence[0].numpy().reshape(33, 4)
        axis.scatter(points[:, 0], points[:, 1], s=12)
        axis.set_xlim(-1, 1)
        axis.set_ylim(1, -1)
        axis.set_aspect("equal")
        axis.set_title(f"{exercise}/{subject}\ntrue={config.CLASS_NAMES[truth]}, "
                       f"pred={config.CLASS_NAMES[guess]}")
        axis.axis("off")
    for axis in axes[len(errors):]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
