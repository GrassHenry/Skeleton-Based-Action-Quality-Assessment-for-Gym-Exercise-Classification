"""Extract continuous MediaPipe pose sequences from exercise videos.

Example:
    python extract_skeletons.py --input_dir ./data --output_dir ./processed_data

Each output array has shape ``(total_frames, 136)``: 33 landmarks multiplied
by ``x, y, z, visibility`` plus four biomechanical angle features. Frames
without a detected pose remain zero-filled.
"""
import argparse
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from tqdm import tqdm


VIDEO_EXTENSIONS = {".mp4", ".avi"}
NUM_LANDMARKS = 33
FEATURES_PER_LANDMARK = 4
COORDINATE_FEATURE_COUNT = NUM_LANDMARKS * FEATURES_PER_LANDMARK
ANGLE_FEATURE_COUNT = 4
FEATURE_COUNT = COORDINATE_FEATURE_COUNT + ANGLE_FEATURE_COUNT


def normalize_skeleton(sequence: np.ndarray) -> np.ndarray:
    """Convert absolute landmark coordinates to hip-centered relative coordinates."""
    expected_shape = (sequence.shape[0], NUM_LANDMARKS, FEATURES_PER_LANDMARK)
    landmarks = sequence.reshape(expected_shape).copy()
    hip_midpoint = (landmarks[:, 23, :3] + landmarks[:, 24, :3]) / 2.0
    landmarks[:, :, :3] -= hip_midpoint[:, None, :]
    return landmarks.reshape(sequence.shape).astype(np.float32, copy=False)


def _joint_angle(points: np.ndarray, first: int, middle: int, last: int) -> np.ndarray:
    """Return angle ABC in degrees for every frame in a landmark sequence."""
    vector_a = points[:, first, :3] - points[:, middle, :3]
    vector_b = points[:, last, :3] - points[:, middle, :3]
    denominator = np.linalg.norm(vector_a, axis=1) * np.linalg.norm(vector_b, axis=1)
    cosine = np.divide(
        np.sum(vector_a * vector_b, axis=1), denominator,
        out=np.zeros_like(denominator), where=denominator > 1e-8,
    )
    angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))).astype(np.float32)
    return np.where(denominator > 1e-8, angles, 0.0).astype(np.float32)


def calculate_squat_angles(sequence: np.ndarray) -> np.ndarray:
    """Calculate left/right knee flexion and hip hinge angles per frame."""
    points = sequence[:, :COORDINATE_FEATURE_COUNT].reshape(
        -1, NUM_LANDMARKS, FEATURES_PER_LANDMARK)
    angles = np.column_stack((
        _joint_angle(points, 23, 25, 27),  # left hip-knee-ankle
        _joint_angle(points, 24, 26, 28),  # right hip-knee-ankle
        _joint_angle(points, 11, 23, 25),  # left shoulder-hip-knee
        _joint_angle(points, 12, 24, 26),  # right shoulder-hip-knee
    ))
    return angles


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
    """Return the first detected pose's real-world 33 landmarks."""
    if detector_kind == "solutions":
        result = detector.process(rgb_frame)
        return (result.pose_world_landmarks.landmark
                if result.pose_world_landmarks else None)

    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect(image)
    return result.pose_landmarks[0] if result.pose_landmarks else None


def extract_video(video_path: Path) -> np.ndarray:
    """Extract one skeleton row for every frame in ``video_path``."""
    try:
        import mediapipe as mp
    except ImportError as error:
        raise RuntimeError(
            "MediaPipe is required for extraction. Install it with "
            "'pip install mediapipe' or 'pip install -r requirements.txt'."
        ) from error
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    detector_kind, detector = _create_pose_detector(mp)
    coordinate_frames = []
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            landmarks = _detect_landmarks(detector_kind, detector, mp, rgb_frame)
            if landmarks:
                coordinate_frame = np.asarray(
                    [[landmark.x, landmark.y, landmark.z, landmark.visibility]
                     for landmark in landmarks],
                    dtype=np.float32,
                ).reshape(-1)
            else:
                coordinate_frame = np.zeros(COORDINATE_FEATURE_COUNT, dtype=np.float32)
            coordinate_frames.append(coordinate_frame)
    finally:
        if hasattr(detector, "close"):
            detector.close()
        capture.release()

    coordinate_sequence = np.asarray(coordinate_frames, dtype=np.float32)
    if coordinate_sequence.size == 0:
        coordinate_sequence = np.empty((0, COORDINATE_FEATURE_COUNT), dtype=np.float32)
    normalized = normalize_skeleton(coordinate_sequence)
    angles = calculate_squat_angles(normalized)
    return np.concatenate((normalized, angles), axis=1)


def process_dataset(input_dir: Path, output_dir: Path) -> tuple[int, int]:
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
            skeleton = extract_video(video_path)
            if skeleton.ndim != 2 or skeleton.shape[1] != FEATURE_COUNT:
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
    return parser.parse_args()


def main():
    args = parse_args()
    succeeded, failed = process_dataset(args.input_dir, args.output_dir)
    print(f"Completed: {succeeded} videos saved, {failed} failures")


if __name__ == "__main__":
    main()