"""Find real Transformer failure/success cases and plot deepest squat poses."""
from pathlib import Path

import matplotlib.pyplot as plt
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
    from .utils import set_seed
except ImportError:
    import config
    from models import build_model
    from skeleton_dataset import SkeletonDataset
    from train import _run_epoch
    from utils import set_seed


SKELETON_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32),
]


def train_and_predict(data_dir, batch_size=64):
    records = SkeletonDataset(data_dir, exercise_filter="squat").records
    groups = np.asarray([record["subject"] for record in records])
    splitter = GroupKFold(n_splits=5)
    results = []
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(np.arange(len(records)), groups=groups), start=1
    ):
        set_seed(config.SEED + fold)
        train_records = [records[index] for index in train_idx]
        test_records = [records[index] for index in test_idx]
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
        model = build_model("transformer").to(config.DEVICE)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
        scaler = torch.amp.GradScaler("cuda", enabled=config.DEVICE.type == "cuda")
        for _ in range(config.EPOCHS):
            _run_epoch(model, train_loader, criterion, config.DEVICE, optimizer, scaler,
                        config.GRADIENT_ACCUMULATION_STEPS)
        model.eval()
        with torch.no_grad():
            for batch_start, batch in enumerate(test_loader):
                inputs = batch["input"].to(config.DEVICE)
                masks = batch["padding_mask"].to(config.DEVICE)
                predictions = model(inputs, padding_mask=masks).argmax(dim=1).cpu().numpy()
                for offset, prediction in enumerate(predictions):
                    record = test_records[batch_start * batch_size + offset]
                    results.append((record, int(prediction), fold))
    return results


def deepest_frame(path):
    sequence = np.load(path, allow_pickle=False)
    hip_y = sequence[:, (23 * 4) + 1]
    frame = int(np.argmax(hip_y))
    landmarks = sequence[frame, :132].reshape(33, 4)
    return landmarks, frame


def plot_case(axis, case, title):
    record, prediction, fold = case
    landmarks, frame = deepest_frame(record["path"])
    visible = landmarks[:, 3] > 0.05
    for first, second in SKELETON_EDGES:
        if visible[first] and visible[second]:
            axis.plot(
                [landmarks[first, 0], landmarks[second, 0]],
                [landmarks[first, 1], landmarks[second, 1]],
                color="tab:blue", linewidth=2,
            )
    axis.scatter(landmarks[visible, 0], landmarks[visible, 1], color="tab:red", s=18)
    axis.invert_yaxis()
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_title(f"{title}\n{Path(record['path']).name}\nframe {frame}, fold {fold}")
    axis.set_xlabel("normalized X")
    axis.set_ylabel("normalized Y")
    axis.grid(alpha=0.2)


def main():
    data_dir = Path("./segmented_data")
    results = train_and_predict(data_dir)
    false_positives = [
        case for case in results
        if case[0]["label"] == 0 and case[1] == 1
        and "front" in case[0]["path"].lower()
    ]
    correct_diagonal = [
        case for case in results
        if case[0]["label"] == case[1]
        and any(view in case[0]["path"].lower() for view in ("diagonal", "side"))
    ]
    if not false_positives:
        raise RuntimeError("No frontal-view Good->Bad false positive found")
    if not correct_diagonal:
        raise RuntimeError("No correctly classified diagonal/profile sample found")
    false_positive = false_positives[0]
    correct_case = correct_diagonal[0]
    print("False positive:", false_positive[0]["path"], "label=Good prediction=Bad")
    print("Correct case:", correct_case[0]["path"],
          "label=", correct_case[0]["label"], "prediction=", correct_case[1])
    figure, axes = plt.subplots(1, 2, figsize=(12, 6))
    plot_case(axes[0], false_positive, "False Positive: Good predicted Bad")
    plot_case(axes[1], correct_case, "Correct classification")
    figure.suptitle("Transformer Failure Mode at Deepest Squat Frame")
    figure.tight_layout()
    output_path = Path("./failure_mode.png")
    figure.savefig(output_path, dpi=300)
    plt.close(figure)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
