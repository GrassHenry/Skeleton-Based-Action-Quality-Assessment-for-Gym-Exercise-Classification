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
    from .skeleton_dataset import get_dataloaders as get_skeleton_dataloaders
    from .models import build_model
    from .utils import AverageMeter, plot_curves, save_checkpoint, set_seed
except ImportError:
    import config
    from dataset import get_dataloaders
    from skeleton_dataset import get_dataloaders as get_skeleton_dataloaders
    from models import build_model
    from utils import AverageMeter, plot_curves, save_checkpoint, set_seed


def _run_epoch(model, loader, criterion, device, optimizer=None, scaler=None,
               accumulation_steps=1):
    training = optimizer is not None
    model.train(training)
    loss_meter = AverageMeter()
    correct = 0
    total = 0
    iterator = tqdm(loader, desc="train" if training else "val", leave=False)
    for batch in iterator:
        inputs = batch["input" if "input" in batch else "video"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        if training and (total % accumulation_steps == 0):
            optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=device.type == "cuda"):
            logits = model(inputs)
            loss = criterion(logits, labels) / accumulation_steps
        if training:
            scaler.scale(loss).backward()
            is_last_batch = total + inputs.size(0) >= len(loader.dataset)
            if ((total + inputs.size(0)) // inputs.size(0)) % accumulation_steps == 0 or is_last_batch:
                scaler.step(optimizer)
                scaler.update()
        predictions = logits.argmax(dim=1)
        loss_meter.update(loss.item() * accumulation_steps, inputs.size(0))
        correct += (predictions == labels).sum().item()
        total += inputs.size(0)
        iterator.set_postfix(loss=f"{loss_meter.average:.4f}", acc=f"{correct / max(total, 1):.3f}")
    return loss_meter.average, correct / max(total, 1)


def _overfit_one_batch(model, loader, criterion, device, steps=50):
    """Train repeatedly on one immutable batch to diagnose the learning path."""
    model.train()
    batch = next(iter(loader))
    inputs = batch["input" if "input" in batch else "video"].to(device, non_blocking=True)
    labels = batch["label"].to(device, non_blocking=True)
    optimizer = AdamW(model.parameters(), lr=max(config.LR, 3e-3), weight_decay=0.0)
    print(f"Overfit batch: input={tuple(inputs.shape)} dtype={inputs.dtype} "
          f"range=({inputs.min().item():.4f}, {inputs.max().item():.4f}) "
          f"labels={labels.tolist()}")
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        accuracy = (logits.argmax(dim=1) == labels).float().mean().item()
        print(f"overfit step {step:02d}/{steps} | loss {loss.item():.6f} | "
              f"accuracy {accuracy:.3f}")


def train(model_name: str = config.MODEL_TYPE, data_dir: str = None,
          batch_size: int = config.BATCH_SIZE,
          accumulation_steps: int = config.GRADIENT_ACCUMULATION_STEPS,
          num_frames: int = config.NUM_FRAMES, frame_size: int = config.FRAME_SIZE,
          overfit_one_batch: bool = False,
          pretrained_3dcnn: bool = config.PRETRAINED_3DCNN,
          exercise: str = None,
          skeleton_input: bool = False):
    """Train one model and return its checkpoint path and metric history."""
    set_seed(config.SEED)
    use_skeleton = skeleton_input or model_name == "skeleton_lstm"
    loader_factory = get_skeleton_dataloaders if use_skeleton else get_dataloaders
    if use_skeleton:
        train_loader, val_loader, _, info = loader_factory(
            data_dir, batch_size=batch_size,
            exercise_filter=exercise or config.SKELETON_EXERCISE_FILTER)
    else:
        train_loader, val_loader, _, info = loader_factory(
            data_dir, batch_size=batch_size, num_frames=num_frames,
            frame_size=frame_size, exercise=exercise)
    device = config.DEVICE
    print(f"Training {model_name} on {device} | batch={batch_size} | "
          f"frames={num_frames} | frame_size={frame_size}")
    if device.type != "cuda":
        print("WARNING: CUDA is unavailable; training will be very slow on CPU.")
    model = build_model(model_name, pretrained_3dcnn=pretrained_3dcnn,
                        skeleton_input=use_skeleton).to(device)
    criterion = nn.CrossEntropyLoss(weight=info["class_weights"].to(device))
    if overfit_one_batch:
        _overfit_one_batch(model, train_loader, criterion, device)
        return None, {}
    optimizer = AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == "cuda")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    checkpoint_prefix = "skeleton_" if use_skeleton else "video_"
    checkpoint_path = Path(config.CHECKPOINT_DIR) / f"best_{checkpoint_prefix}{model_name}.pth"

    for epoch in range(1, config.EPOCHS + 1):
        started = time.time()
        train_loss, train_acc = _run_epoch(model, train_loader, criterion, device,
                                           optimizer, scaler, accumulation_steps)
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
