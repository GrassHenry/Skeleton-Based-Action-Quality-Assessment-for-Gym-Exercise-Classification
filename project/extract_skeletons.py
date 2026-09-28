"""Extract fixed-length MediaPipe pose sequences from exercise videos.

Example:
    python extract_skeletons.py --input_dir ./data --output_dir ./processed_data

Each output array has shape ``(16, 132)``: 33 landmarks multiplied by
``x, y, z, visibility``. Frames without a detected pose remain zero-filled.
"""
import argparse
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from tqdm import tqdm


VIDEO_EXTENSIONS = {".mp4", ".avi"}
NUM_FRAMES = 16
NUM_LANDMARKS = 33
FEATURES_PER_LANDMARK = 4
FEATURE_COUNT = NUM_LANDMARKS * FEATURES_PER_LANDMARK


def normalize_skeleton(sequence: np.ndarray) -> np.ndarray:
    """Convert absolute landmark coordinates to hip-centered relative coordinates."""
    expected_shape = (sequence.shape[0], NUM_LANDMARKS, FEATURES_PER_LANDMARK)
    landmarks = sequence.reshape(expected_shape).copy()
    hip_midpoint = (landmarks[:, 23, :3] + landmarks[:, 24, :3]) / 2.0
    landmarks[:, :, :3] -= hip_midpoint[:, None, :]
    return landmarks.reshape(sequence.shape).astype(np.float32, copy=False)


def iter_videos(input_dir: Path) -> Iterable[Path]:
    """Yield supported videos recursively in deterministic path order."""
    return sorted(
        path for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def _create_pose_detector(mp):
    """Create a legacy Solutions pose detector or a Tasks PoseLandmarker."""
    if hasattr(mp, "solutions"):
        return "solutions", mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    raise RuntimeError(
        "This MediaPipe installation has no 'solutions' API. Install the "
        "supported version with: pip install mediapipe==0.10.21"
    )


def _detect_landmarks(detector_kind, detector, mp, rgb_frame):
    """Return the first detected pose's 33 landmarks for either API."""
    if detector_kind == "solutions":
        result = detector.process(rgb_frame)
        return result.pose_landmarks.landmark if result.pose_landmarks else None

    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect(image)
    return result.pose_landmarks[0] if result.pose_landmarks else None


def extract_video(video_path: Path, num_frames: int = NUM_FRAMES) -> np.ndarray:
    """Extract up to ``num_frames`` poses and zero-pad the remaining sequence."""
    try:
        import mediapipe as mp
    except ImportError as error:
        raise RuntimeError(
            "MediaPipe is required for extraction. Install it with "
            "'pip install mediapipe' or 'pip install -r requirements.txt'."
        ) from error
    sequence = np.zeros((num_frames, FEATURE_COUNT), dtype=np.float32)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    detector_kind, detector = _create_pose_detector(mp)
    try:
        frame_index = 0
        while frame_index < num_frames:
            success, frame = capture.read()
            if not success:
                break
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            landmarks = _detect_landmarks(detector_kind, detector, mp, rgb_frame)
            if landmarks:
                sequence[frame_index] = np.asarray(
                    [[landmark.x, landmark.y, landmark.z, landmark.visibility]
                     for landmark in landmarks],
                    dtype=np.float32,
                ).reshape(-1)
            frame_index += 1
    finally:
        if hasattr(detector, "close"):
            detector.close()
        capture.release()

    return normalize_skeleton(sequence)


def process_dataset(input_dir: Path, output_dir: Path,
                    num_frames: int = NUM_FRAMES) -> tuple[int, int]:
    """Extract all videos, preserving paths and good/bad directory labels."""
    videos = list(iter_videos(input_dir))
    if not videos:
        raise FileNotFoundError(
            f"No .mp4 or .avi videos found under {input_dir}"
        )

    succeeded = 0
    failed = 0
    for video_path in tqdm(videos, desc="Extracting skeletons"):
        relative_path = video_path.relative_to(input_dir).with_suffix(".npy")
        output_path = output_dir / relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            skeleton = extract_video(video_path, num_frames=num_frames)
            if skeleton.shape != (num_frames, FEATURE_COUNT):
                raise ValueError(f"Unexpected output shape: {skeleton.shape}")
            np.save(output_path, skeleton)
            succeeded += 1
        except Exception as error:
            failed += 1
            print(f"Failed: {video_path}\n  {error}")
    return succeeded, failed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, default=Path("./data"),
                        help="Root directory containing exercise/good and exercise/bad")
    parser.add_argument("--output_dir", type=Path, default=Path("./processed_data"),
                        help="Directory for mirrored .npy skeleton files")
    parser.add_argument("--num_frames", type=int, default=NUM_FRAMES,
                        help="Fixed sequence length; defaults to 16")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_frames <= 0:
        raise ValueError("--num_frames must be positive")
    succeeded, failed = process_dataset(
        args.input_dir, args.output_dir, num_frames=args.num_frames)
    print(f"Completed: {succeeded} videos saved, {failed} failures")


if __name__ == "__main__":
    main()