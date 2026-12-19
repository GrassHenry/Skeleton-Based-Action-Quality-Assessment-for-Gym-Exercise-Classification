"""Segment continuous squat skeleton sequences into kinematic repetitions.

Run from the project directory with::

    python segment_dataset.py

Only files containing ``squat`` in their path and at least 100 frames are
processed.  Short padded model inputs are skipped automatically.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

try:
    from .preprocess_skeletons import auto_segment_reps, plot_segmentation
except ImportError:
    from preprocess_skeletons import auto_segment_reps, plot_segmentation


MIN_SEQUENCE_FRAMES = 100


def find_samples(input_dir: Path) -> list[Path]:
    """Find all long squat skeleton arrays below ``input_dir``."""
    return [
        path for path in sorted(input_dir.rglob("*.npy"))
        if "squat" in str(path).lower()
    ]


def segment_dataset(
    input_dir: Path = Path("./processed_data/squat/good"),
    output_dir: Path = Path("./segmented_data/squat/good"),
    plot_path: Path = Path("./segmentation_viz.png"),
    target_frames: int = 64,
) -> tuple[list[Path], list[Path], Path]:
    """Segment every eligible squat sequence and save one diagnostic plot."""
    if target_frames <= 0:
        raise ValueError("target_frames must be positive")

    candidates = find_samples(input_dir)
    if not candidates:
        raise FileNotFoundError(
            f"No skeleton files containing 'squat' found under {input_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_paths = []
    segment_paths = []
    plot_saved = False
    for sample_path in candidates:
        skeleton_sequence = np.load(sample_path, allow_pickle=False)
        if len(skeleton_sequence) < MIN_SEQUENCE_FRAMES:
            print(f"Skipping {sample_path}: only {len(skeleton_sequence)} frames")
            continue

        rep_segments, smoothed_signal, peaks = auto_segment_reps(
            skeleton_sequence, target_frames=target_frames
        )
        processed_paths.append(sample_path)
        for rep_index, segment in enumerate(rep_segments, start=1):
            segment_path = output_dir / f"{sample_path.stem}_rep{rep_index}.npy"
            np.save(segment_path, np.asarray(segment, dtype=np.float32))
            segment_paths.append(segment_path)

        if not plot_saved and len(peaks) > 0:
            plot_path.parent.mkdir(parents=True, exist_ok=True)
            plot_segmentation(smoothed_signal, peaks, output_path=plot_path)
            plot_saved = True

    if not processed_paths:
        raise RuntimeError("No squat skeleton sequence contains at least 100 frames")
    if not plot_saved:
        raise RuntimeError(
            "Eligible squat sequences were found, but no repetitions were detected"
        )
    return processed_paths, segment_paths, plot_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, default=Path("./processed_data/squat/good"))
    parser.add_argument("--output_dir", type=Path, default=Path("./segmented_data/squat/good"))
    parser.add_argument("--plot_path", type=Path, default=Path("./segmentation_viz.png"))
    parser.add_argument("--target_frames", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_paths, segment_paths, plot_path = segment_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        plot_path=args.plot_path,
        target_frames=args.target_frames,
    )
    print(f"Processed squat sequences: {len(processed_paths)}")
    print(f"Detected repetitions: {len(segment_paths)}")
    for segment_path in segment_paths:
        print(f"Saved: {segment_path}")
    print(f"Saved: {plot_path}")


if __name__ == "__main__":
    main()