"""Test metrics, confusion matrix, exercise breakdown, and error analysis."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

try:
    from . import config
    from .dataset import get_dataloaders
    from .models import build_model
    from .utils import load_checkpoint, plot_confusion_matrix
except ImportError:
    import config
    from dataset import get_dataloaders
    from models import build_model
    from utils import load_checkpoint, plot_confusion_matrix


def evaluate(model_name: str, data_dir: str = None, checkpoint_path: str = None):
    """Evaluate a checkpoint and save all plots under the configured output dir."""
    _, _, test_loader, _ = get_dataloaders(data_dir)
    model = build_model(model_name).to(config.DEVICE)
    checkpoint = Path(checkpoint_path or (config.CHECKPOINT_DIR / f"best_{model_name}.pth"))
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    load_checkpoint(checkpoint, model)
    model.eval()
    labels, predictions, exercises, errors = [], [], [], []
    with torch.no_grad():
        for batch in test_loader:
            logits = model(batch["video"].to(config.DEVICE))
            predicted = logits.argmax(dim=1).cpu().tolist()
            actual = batch["label"].tolist()
            labels.extend(actual)
            predictions.extend(predicted)
            exercises.extend(batch["exercise"])
            for index, (truth, guess) in enumerate(zip(actual, predicted)):
                if truth != guess and len(errors) < 16:
                    errors.append((batch["video"][index], truth, guess,
                                   batch["exercise"][index], batch["subject"][index]))
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    print(f"Test accuracy: {accuracy_score(labels, predictions):.4f}")
    print(classification_report(labels, predictions, labels=[0, 1],
                                target_names=config.CLASS_NAMES, zero_division=0))
    output_dir = Path(config.OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(matrix, config.CLASS_NAMES, output_dir / f"confusion_{model_name}.png")
    print("Per-exercise accuracy:")
    for exercise in sorted(set(exercises)):
        selected = [i for i, name in enumerate(exercises) if name == exercise]
        score = accuracy_score([labels[i] for i in selected], [predictions[i] for i in selected])
        print(f"  {exercise}: {score:.4f} ({len(selected)} samples)")
    _plot_errors(errors, output_dir / f"errors_{model_name}.png")
    return {"accuracy": accuracy_score(labels, predictions), "confusion_matrix": matrix,
            "labels": labels, "predictions": predictions, "errors": errors}


def _plot_errors(errors, path: Path):
    """Save the first decoded frame of each misclassified clip for inspection."""
    if not errors:
        print("No misclassified examples to plot.")
        return
    columns = 4
    rows = (len(errors) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(12, 3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, (video, truth, guess, exercise, subject) in zip(axes, errors):
        frame = video[:, 0].permute(1, 2, 0).numpy()
        frame = frame * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        axis.imshow(np.clip(frame, 0, 1))
        axis.set_title(f"{exercise}/{subject}\ntrue={config.CLASS_NAMES[truth]}, pred={config.CLASS_NAMES[guess]}")
        axis.axis("off")
    for axis in axes[len(errors):]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
