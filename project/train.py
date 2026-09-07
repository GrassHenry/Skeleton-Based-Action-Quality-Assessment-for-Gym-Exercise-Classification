"""Training entry point for the exercise-quality video classifiers."""
import time
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

try:
    from . import config
    from .dataset import get_dataloaders
    from .models import build_model
    from .utils import AverageMeter, plot_curves, save_checkpoint, set_seed
except ImportError:
    import config
    from dataset import get_dataloaders
    from models import build_model
    from utils import AverageMeter, plot_curves, save_checkpoint, set_seed


def _run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    loss_meter = AverageMeter()
    correct = 0
    total = 0
    iterator = tqdm(loader, desc="train" if training else "val", leave=False)
    for batch in iterator:
        video = batch["video"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            logits = model(video)
            loss = criterion(logits, labels)
        if training:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        predictions = logits.argmax(dim=1)
        loss_meter.update(loss.item(), video.size(0))
        correct += (predictions == labels).sum().item()
        total += video.size(0)
        iterator.set_postfix(loss=f"{loss_meter.average:.4f}", acc=f"{correct / max(total, 1):.3f}")
    return loss_meter.average, correct / max(total, 1)


def train(model_name: str = config.MODEL_TYPE, data_dir: str = None):
    """Train one model and return its checkpoint path and metric history."""
    set_seed(config.SEED)
    train_loader, val_loader, _, info = get_dataloaders(data_dir)
    device = config.DEVICE
    model = build_model(model_name).to(device)
    criterion = nn.CrossEntropyLoss(weight=info["class_weights"].to(device))
    optimizer = AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    checkpoint_path = Path(config.CHECKPOINT_DIR) / f"best_{model_name}.pth"

    for epoch in range(1, config.EPOCHS + 1):
        started = time.time()
        train_loss, train_acc = _run_epoch(model, train_loader, criterion, device,
                                           optimizer, scaler)
        with torch.no_grad():
            val_loss, val_acc = _run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch:02d}/{config.EPOCHS} | {time.time() - started:.1f}s | "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            save_checkpoint({"epoch": epoch, "model_state_dict": model.state_dict(),
                             "optimizer_state_dict": optimizer.state_dict(),
                             "model_name": model_name, "val_loss": val_loss,
                             "val_acc": val_acc}, checkpoint_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.EARLY_STOPPING_PATIENCE:
                print(f"Early stopping after {epoch} epochs.")
                break
    plot_curves(history, Path(config.OUTPUT_DIR) / f"curves_{model_name}.png")
    return checkpoint_path, history


if __name__ == "__main__":
    train()
