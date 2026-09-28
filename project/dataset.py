"""Video dataset and reproducible train/validation/test data loaders."""
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import hashlib
import random
import re

import cv2
import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF
from PIL import Image

try:
    from . import config
except ImportError:
    import config


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def _subject_from_path(path: Path) -> str:
    """Use a subject token when present, otherwise keep the video stem."""
    match = re.search(r"(?:subject|person|athlete)[_-]?([a-zA-Z0-9]+)", path.stem, re.I)
    return match.group(1) if match else path.stem


class VideoDataset(Dataset):
    """Read uniformly sampled RGB clips from ``exercise/good|bad`` folders."""

    def __init__(self, data_dir: str, records: Optional[Sequence[Dict]] = None,
                 train: bool = False, num_frames: int = config.NUM_FRAMES,
                 frame_size: int = config.FRAME_SIZE,
                 exercise: Optional[str] = None):
        self.data_dir = Path(data_dir)
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.train = train
        self.augment = train and config.AUGMENT_TRAIN
        self.records = list(records) if records is not None else self._collect_records(exercise)
        self.transform = self._build_transform(train)
        self.cache_dir = Path(config.VIDEO_CACHE_DIR) / f"{num_frames}_{frame_size}"

    def _collect_records(self, exercise: Optional[str] = None) -> List[Dict]:
        records = []
        for exercise_dir in sorted(self.data_dir.iterdir()):
            if not exercise_dir.is_dir():
                continue
            exercise_name = exercise_dir.name
            if exercise is not None and exercise_name != exercise:
                continue
            for class_name, label in (("good", 0), ("bad", 1)):
                class_dir = exercise_dir / class_name
                if not class_dir.is_dir():
                    continue
                for path in sorted(class_dir.rglob("*")):
                    if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                        records.append({
                            "path": str(path),
                            "label": label,
                            "exercise": exercise_name,
                            "subject": _subject_from_path(path),
                        })
        if not records:
            raise FileNotFoundError(
                f"No supported videos found under {self.data_dir}. "
                "Expected exercise/good and exercise/bad folders."
            )
        return records

    def _build_transform(self, train: bool):
        """Return a frame transform for validation; train augmentation is clip-aware."""
        if train and config.AUGMENT_TRAIN:
            return None
        return transforms.Compose([
            transforms.Resize(self.frame_size + 32),
            transforms.CenterCrop(self.frame_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def _transform_clip(self, frames: List[Image.Image]) -> torch.Tensor:
        """Transform all frames with one shared crop, flip, and color adjustment."""
        if not self.augment:
            transformed = [self.transform(frame) for frame in frames]
        else:
            crop = transforms.RandomResizedCrop.get_params(
                frames[0], scale=(0.8, 1.0), ratio=(3 / 4, 4 / 3))
            flip = random.random() < 0.5
            color_order, brightness, contrast, saturation, hue = transforms.ColorJitter.get_params(
                brightness=(0.8, 1.2), contrast=(0.8, 1.2),
                saturation=(0.8, 1.2), hue=(-0.1, 0.1))
            transformed = []
            for frame in frames:
                frame = TF.resized_crop(frame, *crop, (self.frame_size, self.frame_size))
                if flip:
                    frame = TF.hflip(frame)
                for operation in color_order:
                    if operation == 0:
                        frame = TF.adjust_brightness(frame, brightness)
                    elif operation == 1:
                        frame = TF.adjust_contrast(frame, contrast)
                    elif operation == 2:
                        frame = TF.adjust_saturation(frame, saturation)
                    elif operation == 3:
                        frame = TF.adjust_hue(frame, hue)
                frame = TF.to_tensor(frame)
                frame = TF.normalize(frame, [0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])
                transformed.append(frame)
        return torch.stack(transformed, dim=0)

    def _read_video(self, path: str) -> List[Image.Image]:
        cache_key = hashlib.md5(str(Path(path).resolve()).encode("utf-8")).hexdigest()
        cache_path = self.cache_dir / f"{cache_key}.npz"
        if config.CACHE_VIDEO_FRAMES and cache_path.exists():
            cached = np.load(cache_path)["frames"]
            return [Image.fromarray(frame) for frame in cached]

        capture = cv2.VideoCapture(path)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            capture.release()
            raise RuntimeError(f"Could not read frames from video: {path}")
        indices = np.linspace(0, frame_count - 1, self.num_frames).astype(np.int64)
        frames = []
        # Seek directly to sampled frames; scanning long videos is much slower.
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            success, frame = capture.read()
            if not success:
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (self.frame_size + 32, self.frame_size + 32),
                               interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(frame))
        capture.release()
        if not frames:
            raise RuntimeError(f"Video contains no decodable frames: {path}")
        if config.CACHE_VIDEO_FRAMES:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, frames=np.stack([np.asarray(frame) for frame in frames]))
        return frames

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        frames = self._read_video(record["path"])
        # A broken/short decode is padded by repeating the last valid frame.
        frames.extend([frames[-1]] * (self.num_frames - len(frames)))
        frames = frames[:self.num_frames]
        clip = self._transform_clip(frames)
        return {
            "video": clip.permute(1, 0, 2, 3).contiguous(),
            "label": int(record["label"]),
            "exercise": record["exercise"],
            "subject": record["subject"],
        }


def _subject_split(records: Sequence[Dict], seed: int) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Split by subject so no person's videos cross train/validation/test."""
    records = list(records)
    indices = np.arange(len(records))
    groups = np.array([item["subject"] for item in records])
    first_split = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(first_split.split(indices, groups=groups))
    second_split = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    temp_relative_val, temp_relative_test = next(
        second_split.split(temp_idx, groups=groups[temp_idx]))
    val_idx = temp_idx[temp_relative_val]
    test_idx = temp_idx[temp_relative_test]
    return ([records[i] for i in train_idx], [records[i] for i in val_idx],
            [records[i] for i in test_idx])


def get_dataloaders(data_dir: str = None, batch_size: int = config.BATCH_SIZE,
                    num_workers: int = config.NUM_WORKERS,
                    num_frames: int = config.NUM_FRAMES,
                    frame_size: int = config.FRAME_SIZE,
                    exercise: Optional[str] = None):
    """Build loaders and return class weights for weighted cross entropy."""
    root = Path(data_dir) if data_dir else config.DATA_DIR
    all_records = VideoDataset(
        str(root), train=False, num_frames=num_frames,
        frame_size=frame_size, exercise=exercise).records
    train_records, val_records, test_records = _subject_split(all_records, config.SEED)
    train_dataset = VideoDataset(
        str(root), train=True, records=train_records,
        num_frames=num_frames, frame_size=frame_size, exercise=exercise)
    val_dataset = VideoDataset(
        str(root), train=False, records=val_records,
        num_frames=num_frames, frame_size=frame_size, exercise=exercise)
    test_dataset = VideoDataset(
        str(root), train=False, records=test_records,
        num_frames=num_frames, frame_size=frame_size, exercise=exercise)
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
             "val_records": val_records, "test_records": test_records,
             "train_subjects": {item["subject"] for item in train_records},
             "val_subjects": {item["subject"] for item in val_records},
             "test_subjects": {item["subject"] for item in test_records}})