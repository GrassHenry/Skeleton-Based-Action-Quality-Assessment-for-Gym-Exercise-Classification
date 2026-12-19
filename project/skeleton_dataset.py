"""Normalized skeleton dataset, augmentation, and subject-disjoint loaders."""
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import random
import re

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset


GOOD_LABEL = 0
BAD_LABEL = 1

try:
    from . import config
    from .extract_skeletons import calculate_squat_angles
    from .preprocess_skeletons import preprocess_sequence
except ImportError:
    import config
    from extract_skeletons import calculate_squat_angles
    from preprocess_skeletons import preprocess_sequence


def _subject_from_path(path: Path) -> str:
    match = re.search(r"(?:subject|person|athlete)[_-]?([a-zA-Z0-9]+)", path.stem, re.I)
    return match.group(1) if match else path.stem


class SkeletonDataset(Dataset):
    """Load normalized ``(16, 132)`` arrays and augment training samples."""

    def __init__(self, data_dir: str, records: Optional[Sequence[Dict]] = None,
                 exercise_filter: Optional[str] = None, augment: bool = False):
        self.data_dir = Path(data_dir)
        self.exercise_filter = exercise_filter.lower() if exercise_filter else None
        self.augment = augment
        self.records = list(records) if records is not None else self._collect_records()

    def _collect_records(self) -> List[Dict]:
        records = []
        for path in sorted(self.data_dir.rglob("*.npy")):
            if self.exercise_filter and self.exercise_filter not in str(path).lower():
                continue
            class_dir = next((parent for parent in path.parents
                              if parent.name in ("good", "bad")), None)
            if class_dir is None:
                continue
            records.append({
                "path": str(path),
                "label": GOOD_LABEL if class_dir.name == "good" else BAD_LABEL,
                "exercise": class_dir.parent.name,
                "subject": _subject_from_path(path),
            })
        if not records:
            raise FileNotFoundError(
                f"No skeleton .npy files found under {self.data_dir} "
                f"matching exercise_filter={self.exercise_filter!r}."
            )
        return records

    def _fit_sequence_length(self, sequence: np.ndarray) -> np.ndarray:
        """Crop or zero-pad a sequence to the model's fixed temporal length."""
        target = config.SKELETON_FRAMES
        frame_count = sequence.shape[0]
        if frame_count > target:
            max_start = frame_count - target
            start = random.randint(0, max_start) if self.augment else max_start // 2
            return sequence[start:start + target]
        if frame_count < target:
            padded = np.zeros((target, config.SKELETON_FEATURES), dtype=np.float32)
            padded[:frame_count] = sequence
            return padded
        return sequence

    def _augment_sequence(self, sequence: np.ndarray) -> np.ndarray:
        sequence = sequence.copy()
        frame_count = sequence.shape[0]
        landmarks = sequence[:, :config.SKELETON_COORDINATE_FEATURES].reshape(
            frame_count, 33, 4)
        if random.random() < 0.8:
            landmarks[:, :, :3] += np.random.normal(
                0.0, config.SKELETON_NOISE_STD, landmarks[:, :, :3].shape
            ).astype(np.float32)
        sequence[:, :config.SKELETON_COORDINATE_FEATURES] = landmarks.reshape(
            sequence[:, :config.SKELETON_COORDINATE_FEATURES].shape)
        if random.random() < config.SKELETON_FRAME_DROP_PROB:
            sequence[random.randrange(frame_count), :] = 0.0
        if random.random() < config.SKELETON_SHIFT_PROB:
            shift = random.choice((-2, -1, 1, 2))
            shifted = np.zeros_like(sequence)
            if shift > 0:
                shifted[shift:] = sequence[:-shift]
            else:
                shifted[:shift] = sequence[-shift:]
            sequence = shifted
        return sequence.astype(np.float32, copy=False)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        sequence = np.load(record["path"], allow_pickle=False).astype(np.float32, copy=False)
        if sequence.ndim == 2 and sequence.shape[1] == config.SKELETON_COORDINATE_FEATURES:
            # Compatibility path for arrays created before angle features were added.
            sequence = np.concatenate(
                (sequence, calculate_squat_angles(sequence)), axis=1)
        if sequence.ndim != 2 or sequence.shape[1] != config.SKELETON_FEATURES:
            raise ValueError(
                f"{record['path']} has shape {sequence.shape}; expected "
                f"(frames, {config.SKELETON_FEATURES})"
            )
        sequence = self._fit_sequence_length(sequence)
        padding_mask = np.all(
            np.abs(sequence[:, :config.SKELETON_COORDINATE_FEATURES]) < 1e-8,
            axis=1,
        )
        if self.augment:
            sequence = self._augment_sequence(sequence)
        return {
            "input": torch.from_numpy(sequence),
            "label": int(record["label"]),
            "padding_mask": torch.from_numpy(padding_mask),
            "exercise": record["exercise"],
            "subject": record["subject"],
        }


class SlidingWindowSkeletonDataset(SkeletonDataset):
    """Materialize active-motion windows without changing record ownership."""

    def __init__(self, data_dir: str, records: Optional[Sequence[Dict]] = None,
                 exercise_filter: Optional[str] = None, augment: bool = False,
                 window_size: int = config.SKELETON_FRAMES,
                 stride: int = config.SKELETON_FRAMES // 2,
                 motion_threshold: float = 1e-3,
                 margin: int = 0):
        super().__init__(data_dir, records, exercise_filter, augment)
        self.window_size = window_size
        self.stride = stride
        self.motion_threshold = motion_threshold
        self.margin = margin
        self.windows = self._index_windows()

    def _index_windows(self):
        windows = []
        for record_index, record in enumerate(self.records):
            sequence = np.load(record["path"], allow_pickle=False).astype(
                np.float32, copy=False
            )
            if sequence.ndim != 2 or sequence.shape[1] not in (
                config.SKELETON_COORDINATE_FEATURES, config.SKELETON_FEATURES
            ):
                raise ValueError(
                    f"{record['path']} has unsupported shape {sequence.shape}"
                )
            for window_index in range(
                len(preprocess_sequence(
                    sequence, self.window_size, self.stride,
                    motion_threshold=self.motion_threshold, margin=self.margin,
                ))
            ):
                windows.append((record_index, window_index))
        if not windows:
            raise ValueError("Sliding-window preprocessing produced no windows")
        return windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index: int):
        record_index, window_index = self.windows[index]
        record = self.records[record_index]
        sequence = np.load(record["path"], allow_pickle=False).astype(
            np.float32, copy=False
        )
        windows = preprocess_sequence(
            sequence, self.window_size, self.stride,
            motion_threshold=self.motion_threshold, margin=self.margin,
        )
        window = windows[window_index]
        if self.augment:
            window = self._augment_sequence(window)
        padding_mask = np.all(
            np.abs(window[:, :config.SKELETON_COORDINATE_FEATURES]) < 1e-8,
            axis=1,
        )
        return {
            "input": torch.from_numpy(window.astype(np.float32, copy=False)),
            "label": int(record["label"]),
            "padding_mask": torch.from_numpy(padding_mask),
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
    return (
        [records[index] for index in train_idx],
        [records[temporary_idx[index]] for index in val_relative],
        [records[temporary_idx[index]] for index in test_relative],
    )


def get_dataloaders(data_dir: str, batch_size: int = config.BATCH_SIZE,
                    num_workers: int = config.NUM_WORKERS,
                    exercise_filter: Optional[str] = config.SKELETON_EXERCISE_FILTER):
    all_records = SkeletonDataset(data_dir, exercise_filter=exercise_filter).records
    train_records, val_records, test_records = _subject_split(all_records, config.SEED)
    datasets = [
        SkeletonDataset(data_dir, records=train_records, augment=True),
        SkeletonDataset(data_dir, records=val_records),
        SkeletonDataset(data_dir, records=test_records),
    ]
    labels = np.array([record["label"] for record in train_records])
    print(f"Label mapping: Good={GOOD_LABEL}, Bad={BAD_LABEL}")
    print("Train class counts: "
          f"Good={(labels == GOOD_LABEL).sum()}, Bad={(labels == BAD_LABEL).sum()}")
    counts = np.bincount(labels, minlength=config.NUM_CLASSES).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32)
    loader_args = {"batch_size": batch_size, "num_workers": num_workers,
                   "pin_memory": config.PIN_MEMORY}
    return (
        DataLoader(datasets[0], shuffle=True, **loader_args),
        DataLoader(datasets[1], shuffle=False, **loader_args),
        DataLoader(datasets[2], shuffle=False, **loader_args),
        {"class_weights": weights, "train_records": train_records,
         "val_records": val_records, "test_records": test_records},
    )
