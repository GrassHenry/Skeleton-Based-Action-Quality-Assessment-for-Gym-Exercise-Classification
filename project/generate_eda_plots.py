"""Generate milestone EDA plots for the processed skeleton dataset."""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


NUM_LANDMARKS = 33
FEATURES_PER_LANDMARK = 4
COORDINATE_FEATURES = NUM_LANDMARKS * FEATURES_PER_LANDMARK
VIDEO_EXTENSIONS = {".mp4", ".avi"}

# MediaPipe landmark indices used for a simple skeletal topology drawing.
EDGES = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
]


def find_files(root: Path, extensions):
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )


def load_first_skeleton(processed_dir: Path) -> np.ndarray:
    files = find_files(processed_dir, {".npy"})
    if not files:
        raise FileNotFoundError(f"No .npy files found under {processed_dir}")
    sequence = np.load(files[0], allow_pickle=False).astype(np.float32)
    if sequence.ndim != 2 or sequence.shape[1] < COORDINATE_FEATURES:
        raise ValueError(f"Expected at least 132 features, got {sequence.shape}")
    return sequence[:, :COORDINATE_FEATURES].reshape(-1, NUM_LANDMARKS, FEATURES_PER_LANDMARK)


def save_skeleton_scatter(processed_dir: Path, output_path: Path):
    sequence = load_first_skeleton(processed_dir)
    frame = sequence[0, :, :3]
    figure = plt.figure(figsize=(8, 7))
    axis = figure.add_subplot(111, projection="3d")
    axis.scatter3D(frame[:, 0], frame[:, 1], frame[:, 2], s=35, c=np.arange(NUM_LANDMARKS), cmap="viridis")
    for start, end in EDGES:
        axis.plot(
            [frame[start, 0], frame[end, 0]],
            [frame[start, 1], frame[end, 1]],
            [frame[start, 2], frame[end, 2]],
            color="black", linewidth=1.5,
        )
    axis.set_title("MediaPipe Skeleton: One Sample Frame")
    axis.set_xlabel("X")
    axis.set_ylabel("Y")
    axis.set_zlabel("Z")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def raw_video_lengths(raw_dir: Path):
    lengths = []
    for path in find_files(raw_dir, VIDEO_EXTENSIONS):
        capture = cv2.VideoCapture(str(path))
        lengths.append(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        capture.release()
    return [length for length in lengths if length > 0]


def skeleton_lengths(processed_dir: Path):
    lengths = []
    for path in find_files(processed_dir, {".npy"}):
        sequence = np.load(path, allow_pickle=False)
        coordinates = sequence[:, :COORDINATE_FEATURES]
        valid = np.any(np.abs(coordinates) > 1e-8, axis=1)
        lengths.append(int(valid.sum()))
    return lengths


def save_length_histogram(raw_dir: Path, processed_dir: Path, output_path: Path):
    lengths = raw_video_lengths(raw_dir)
    source = "raw video"
    if not lengths:
        lengths = skeleton_lengths(processed_dir)
        source = "nonzero skeleton frames"
    if not lengths:
        raise FileNotFoundError("No raw videos or processed skeletons were found")
    figure, axis = plt.subplots(figsize=(8, 5))
    bins = min(30, max(5, len(set(lengths))))
    axis.hist(lengths, bins=bins, color="steelblue", edgecolor="black", alpha=0.85)
    axis.axvline(32, color="red", linestyle="--", linewidth=2, label="Target length = 32")
    axis.set_title(f"Original Sequence Length Distribution ({source})")
    axis.set_xlabel("Original frame count")
    axis.set_ylabel("Number of samples")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def main():
    project_dir = Path(__file__).resolve().parent
    processed_dir = project_dir / "processed_data"
    raw_dir = project_dir / "data"
    output_dir = project_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_skeleton_scatter(processed_dir, output_dir / "skeleton_3d_scatter.png")
    save_length_histogram(raw_dir, processed_dir, output_dir / "sequence_length_hist.png")
    print(f"Saved {output_dir / 'skeleton_3d_scatter.png'}")
    print(f"Saved {output_dir / 'sequence_length_hist.png'}")


if __name__ == "__main__":
    main()
