"""Video dataset and reproducible train/validation/test data loaders."""
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import re

import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

try:
    from . import config
except ImportError:
    import project.config as config


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def _subject_from_path(path: Path) -> str:
    """Use a subject token when present, otherwise keep the video stem."""
    match = re.search(r"(?:subject|person|athlete)[_-]?([a-zA-Z0-9]+)", path.stem, re.I)
    return match.group(1) if match else path.stem


class VideoDataset(Dataset):
    """Read uniformly sampled RGB clips from ``exercise/good|bad`` folders."""

    def __init__(self, data_dir: str, records: Optional[Sequence[Dict]] = None,
                 train: bool = False, num_frames: int = config.NUM_FRAMES,
                 frame_size: int = config.FRAME_SIZE):
        self.data_dir = Path(data_dir)
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.train = train
        self.records = list(records) if records is not None else self._collect_records()
        self.transform = self._build_transform(train)

    def _collect_records(self) -> List[Dict]:
        records = []
        for exercise_dir in sorted(self.data_dir.iterdir()):
            if not exercise_dir.is_dir():
                continue
            exercise = exercise_dir.name
            for class_name, label in (("good", 0), ("bad", 1)):
                class_dir = exercise_dir / class_name
                if not class_dir.is_dir():
                    continue
                for path in sorted(class_dir.rglob("*")):
                    if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                        records.append({
                            "path": str(path),
                            "label": label,
                            "exercise": exercise,
                            "subject": _subject_from_path(path),
                        })
        if not records:
            raise FileNotFoundError(
                f"No supported videos found under {self.data_dir}. "
                "Expected exercise/good and exercise/bad folders."
            )
        return records

    def _build_transform(self, train: bool):
        if train:
            return transforms.Compose([
                transforms.RandomResizedCrop(self.frame_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        return transforms.Compose([
            transforms.Resize(self.frame_size + 32),
            transforms.CenterCrop(self.frame_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def _read_video(self, path: str) -> List[Image.Image]:
        capture = cv2.VideoCapture(path)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            capture.release()
            raise RuntimeError(f"Could not read frames from video: {path}")
        indices = np.linspace(0, frame_count - 1, self.num_frames).astype(np.int64)
        frames = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            success, frame = capture.read()
            if not success:
                break
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        capture.release()
        if not frames:
            raise RuntimeError(f"Video contains no decodable frames: {path}")
        return frames

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        frames = self._read_video(record["path"])
        # A broken/short decode is padded by repeating the last valid frame.
        frames.extend([frames[-1]] * (self.num_frames - len(frames)))
        frames = frames[:self.num_frames]
        clip = torch.stack([self.transform(frame) for frame in frames], dim=0)
        return {
            "video": clip.permute(1, 0, 2, 3).contiguous(),
            "label": int(record["label"]),
            "exercise": record["exercise"],
            "subject": record["subject"],
        }


def _participant_split(records, seed=42):
    """Split records so no participant appears in multiple partitions."""
    records = list(records)
    indices = np.arange(len(records))
    groups = np.array([record["subject"] for record in records])

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=seed,
    )
    train_idx, temporary_idx = next(
        first_split.split(indices, groups=groups)
    )

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=seed,
    )
    val_relative, test_relative = next(
        second_split.split(
            temporary_idx,
            groups=groups[temporary_idx],
        )
    )

    val_idx = temporary_idx[val_relative]
    test_idx = temporary_idx[test_relative]

    return (
        [records[i] for i in train_idx],
        [records[i] for i in val_idx],
        [records[i] for i in test_idx],
    )

def get_dataloaders(data_dir: str = None, batch_size: int = config.BATCH_SIZE,
                    num_workers: int = config.NUM_WORKERS):
    """Build loaders and return class weights for weighted cross entropy."""
    root = Path(data_dir) if data_dir else config.DATA_DIR
    all_records = VideoDataset(str(root), train=False).records
    all_records = [record for record in all_records if record["exercise"].lower() == "squat"]
    train_records, val_records, test_records = _participant_split(all_records, config.SEED)
    train_subjects = {record["subject"] for record in train_records}
    val_subjects = {record["subject"] for record in val_records}
    test_subjects = {record["subject"] for record in test_records}
    assert not train_subjects & val_subjects
    assert not train_subjects & test_subjects
    assert not val_subjects & test_subjects
    train_dataset = VideoDataset(str(root), train=True, records=train_records)
    val_dataset = VideoDataset(str(root), train=False, records=val_records)
    test_dataset = VideoDataset(str(root), train=False, records=test_records)
    train_labels = np.array([item["label"] for item in train_records])
    counts = np.bincount(train_labels, minlength=config.NUM_CLASSES).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32)
    kwargs = {"batch_size": batch_size, "num_workers": num_workers,
              "pin_memory": config.PIN_MEMORY}
    return (DataLoader(train_dataset, shuffle=True, **kwargs),
            DataLoader(val_dataset, shuffle=False, **kwargs),
            DataLoader(test_dataset, shuffle=False, **kwargs),
            {"class_weights": weights, "train_records": train_records,
             "val_records": val_records, "test_records": test_records})