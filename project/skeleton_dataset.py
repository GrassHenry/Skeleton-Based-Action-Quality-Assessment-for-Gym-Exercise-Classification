"""Dataset and subject-disjoint loaders for extracted ``(16, 132)`` pose arrays."""
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import re

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset

try:
    from . import config
except ImportError:
    import config


def _subject_from_path(path: Path) -> str:
    match = re.search(r"(?:subject|person|athlete)[_-]?([a-zA-Z0-9]+)", path.stem, re.I)
    return match.group(1) if match else path.stem


class SkeletonDataset(Dataset):
    """Load pose arrays while retaining their exercise, label, and subject metadata."""

    def __init__(self, data_dir: str, records: Optional[Sequence[Dict]] = None,
                 num_frames: int = config.SKELETON_FRAMES,
                 feature_count: int = config.SKELETON_FEATURES,
                 exercise_filter: Optional[str] = None):
        self.data_dir = Path(data_dir)
        self.num_frames = num_frames
        self.feature_count = feature_count
        self.exercise_filter = exercise_filter.lower() if exercise_filter else None
        self.records = (list(records) if records is not None else
                self._collect_records())

    def _collect_records(self) -> List[Dict]:
        records = []
        for path in sorted(self.data_dir.rglob("*.npy")):
            if self.exercise_filter and self.exercise_filter not in str(path).lower():
                continue
            class_dir = next((parent for parent in path.parents if parent.name in ("good", "bad")), None)
            if class_dir is None:
                continue
            exercise = class_dir.parent.name
            records.append({
                "path": str(path),
                "label": 0 if class_dir.name == "good" else 1,
                "exercise": exercise,
                "subject": _subject_from_path(path),
            })
        if not records:
            raise FileNotFoundError(
                f"No extracted .npy skeletons found under {self.data_dir}. "
                "Run extract_skeletons.py first."
            )
        return records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        sequence = np.load(record["path"]).astype(np.float32, copy=False)
        if sequence.shape != (self.num_frames, self.feature_count):
            raise ValueError(
                f"{record['path']} has shape {sequence.shape}; expected "
                f"({self.num_frames}, {self.feature_count})"
            )
        return {
            "input": torch.from_numpy(sequence),
            "label": int(record["label"]),
            "exercise": record["exercise"],
            "subject": record["subject"],
        }


def _subject_split(records: Sequence[Dict], seed: int):
    records = list(records)
    indices = np.arange(len(records))
    groups = np.array([record["subject"] for record in records])
    first = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temporary_idx = next(first.split(indices, groups=groups))
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_relative, test_relative = next(
        second.split(temporary_idx, groups=groups[temporary_idx]))
    val_idx = temporary_idx[val_relative]
    test_idx = temporary_idx[test_relative]
    return ([records[index] for index in train_idx],
            [records[index] for index in val_idx],
            [records[index] for index in test_idx])


def get_dataloaders(data_dir: str, batch_size: int = config.BATCH_SIZE,
                    num_workers: int = config.NUM_WORKERS,
                    exercise_filter: Optional[str] = None):
    all_records = SkeletonDataset(data_dir, exercise_filter=exercise_filter).records
    train_records, val_records, test_records = _subject_split(all_records, config.SEED)
    datasets = [SkeletonDataset(data_dir, records=records) for records in
                (train_records, val_records, test_records)]
    labels = np.array([record["label"] for record in train_records])
    counts = np.bincount(labels, minlength=config.NUM_CLASSES).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32)
    loader_args = {"batch_size": batch_size, "num_workers": num_workers,
                   "pin_memory": config.PIN_MEMORY}
    return (DataLoader(datasets[0], shuffle=True, **loader_args),
            DataLoader(datasets[1], shuffle=False, **loader_args),
            DataLoader(datasets[2], shuffle=False, **loader_args),
            {"class_weights": weights, "train_records": train_records,
             "val_records": val_records, "test_records": test_records})