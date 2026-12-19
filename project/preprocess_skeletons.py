"""Spatial and temporal preprocessing for MediaPipe skeleton sequences.

Skeleton arrays are expected to have shape ``(frames, features)``.  The first
132 features are 33 landmarks stored as ``x, y, z, visibility``.  Additional
features are preserved by the temporal helpers and can be replaced with the
four biomechanical angle features produced here.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import find_peaks, savgol_filter
import matplotlib.pyplot as plt


NUM_LANDMARKS = 33
FEATURES_PER_LANDMARK = 4
COORDINATE_FEATURE_COUNT = NUM_LANDMARKS * FEATURES_PER_LANDMARK
ANGLE_FEATURE_COUNT = 4

# MediaPipe landmark indices.
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28


def _as_landmarks(sequence: np.ndarray) -> np.ndarray:
    """Return the coordinate portion of a sequence as ``(T, 33, 4)``."""
    array = np.asarray(sequence)
    if array.ndim != 2 or array.shape[1] < COORDINATE_FEATURE_COUNT:
        raise ValueError(
            "sequence must have shape (frames, features) with at least "
            f"{COORDINATE_FEATURE_COUNT} features; got {array.shape}"
        )
    return array[:, :COORDINATE_FEATURE_COUNT].reshape(
        -1, NUM_LANDMARKS, FEATURES_PER_LANDMARK
    )


def compute_joint_angle(
    first: np.ndarray, middle: np.ndarray, last: np.ndarray
) -> np.ndarray:
    """Compute angle ``first-middle-last`` in degrees using 3D vectors.

    The final dimension of each input must contain ``x, y, z``.  Degenerate
    vectors produce zero rather than NaN, which keeps undetected landmarks
    usable in downstream batches.
    """
    first = np.asarray(first, dtype=np.float32)
    middle = np.asarray(middle, dtype=np.float32)
    last = np.asarray(last, dtype=np.float32)
    if first.shape != middle.shape or first.shape != last.shape:
        raise ValueError("joint-point arrays must have matching shapes")
    if first.ndim == 0 or first.shape[-1] != 3:
        raise ValueError("joint-point arrays must end with three coordinates")

    vector_a = first - middle
    vector_b = last - middle
    norm_a = np.linalg.norm(vector_a, axis=-1)
    norm_b = np.linalg.norm(vector_b, axis=-1)
    denominator = norm_a * norm_b
    cosine = np.divide(
        np.sum(vector_a * vector_b, axis=-1),
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 1e-8,
    )
    angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return np.where(denominator > 1e-8, angle, 0.0).astype(np.float32)


def extract_biomechanical_features(sequence: np.ndarray) -> np.ndarray:
    """Return left/right knee and hip-hinge angles for every frame.

    The result has shape ``(frames, 4)`` and contains, in order, left knee,
    right knee, left hip hinge, and right hip hinge angles in degrees.
    """
    landmarks = _as_landmarks(sequence)
    coordinates = landmarks[:, :, :3]
    return np.column_stack(
        (
            compute_joint_angle(
                coordinates[:, LEFT_HIP],
                coordinates[:, LEFT_KNEE],
                coordinates[:, LEFT_ANKLE],
            ),
            compute_joint_angle(
                coordinates[:, RIGHT_HIP],
                coordinates[:, RIGHT_KNEE],
                coordinates[:, RIGHT_ANKLE],
            ),
            compute_joint_angle(
                coordinates[:, LEFT_SHOULDER],
                coordinates[:, LEFT_HIP],
                coordinates[:, LEFT_KNEE],
            ),
            compute_joint_angle(
                coordinates[:, RIGHT_SHOULDER],
                coordinates[:, RIGHT_HIP],
                coordinates[:, RIGHT_KNEE],
            ),
        )
    ).astype(np.float32, copy=False)


def append_biomechanical_features(
    sequence: np.ndarray, replace_existing: bool = True
) -> np.ndarray:
    """Append computed angles, optionally replacing existing angle columns."""
    array = np.asarray(sequence, dtype=np.float32)
    angles = extract_biomechanical_features(array)
    if replace_existing and array.shape[1] >= COORDINATE_FEATURE_COUNT + ANGLE_FEATURE_COUNT:
        return np.concatenate(
            (array[:, :COORDINATE_FEATURE_COUNT], angles, array[:, COORDINATE_FEATURE_COUNT + ANGLE_FEATURE_COUNT:]),
            axis=1,
        )
    return np.concatenate((array, angles), axis=1)


def compute_motion_energy(sequence: np.ndarray) -> np.ndarray:
    """Return mean per-landmark frame-to-frame 3D displacement.

    The first frame has zero energy.  Visibility is not used to scale the
    value, because zero-filled missing frames should naturally be treated as
    low-motion regions by :func:`trim_static_frames`.
    """
    coordinates = _as_landmarks(sequence)[:, :, :3]
    energy = np.zeros(coordinates.shape[0], dtype=np.float32)
    if len(coordinates) > 1:
        displacement = np.linalg.norm(np.diff(coordinates, axis=0), axis=2)
        energy[1:] = displacement.mean(axis=1)
    return energy


def trim_static_frames(
    sequence: np.ndarray, threshold: float = 1e-3, margin: int = 0
) -> np.ndarray:
    """Trim low-motion frames at both ends while retaining a safe fallback.

    ``threshold`` is compared with :func:`compute_motion_energy`.  ``margin``
    active-neighbor frames are retained on each side of the active interval.
    If no frame exceeds the threshold, the original sequence is returned.
    """
    array = np.asarray(sequence)
    if array.ndim != 2:
        raise ValueError(f"sequence must be 2D; got {array.shape}")
    if threshold < 0 or margin < 0:
        raise ValueError("threshold and margin must be non-negative")
    if len(array) == 0:
        return array.copy()

    active = np.flatnonzero(compute_motion_energy(array) > threshold)
    if active.size == 0:
        return array.copy()
    start = max(0, int(active[0]) - margin)
    end = min(len(array), int(active[-1]) + margin + 1)
    return array[start:end].copy()


def sliding_windows(
    sequence: np.ndarray,
    window_size: int,
    stride: int,
    pad_short: bool = True,
) -> np.ndarray:
    """Extract overlapping windows and optionally zero-pad short sequences.

    A final window is included whenever needed to cover the sequence tail.
    The returned shape is ``(windows, window_size, features)``.
    """
    array = np.asarray(sequence, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"sequence must be 2D; got {array.shape}")
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive")
    if len(array) < window_size:
        if not pad_short:
            return np.empty((0, window_size, array.shape[1]), dtype=np.float32)
        padded = np.zeros((window_size, array.shape[1]), dtype=np.float32)
        padded[: len(array)] = array
        return padded[None, ...]

    starts = list(range(0, len(array) - window_size + 1, stride))
    final_start = len(array) - window_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return np.stack([array[start:start + window_size] for start in starts])


def preprocess_sequence(
    sequence: np.ndarray,
    window_size: int,
    stride: int,
    motion_threshold: float = 1e-3,
    margin: int = 0,
    append_angles: bool = True,
    pad_short: bool = True,
) -> np.ndarray:
    """Trim static boundaries, add angles, and return active sliding windows."""
    trimmed = trim_static_frames(sequence, threshold=motion_threshold, margin=margin)
    transformed = (
        append_biomechanical_features(trimmed)
        if append_angles
        else np.asarray(trimmed, dtype=np.float32)
    )
    return sliding_windows(transformed, window_size, stride, pad_short=pad_short)

def auto_segment_reps(skeleton_sequence, target_frames=64):
    """
    Automatically slices a continuous video of multiple squats into individual reps.

    Args:
        skeleton_sequence: NumPy array of shape (total_frames, 132) or (total_frames, 33, 4)
        target_frames: The fixed length to extract around the bottom of the squat.

    Returns:
        list of numpy arrays, where each array is a single isolated repetition.
    """
    # 1. Extract the signal: Get the Y-coordinate of the Left Hip (MediaPipe Landmark 23)
    # Note: If your data is flattened to 132, the Y coord of landmark 23 is usually at index (23 * 4) + 1
    # Adjust this index based on exactly how your 132-dim array is flattened!
    hip_y_index = (23 * 4) + 1
    raw_signal = skeleton_sequence[:, hip_y_index]

    # 2. Smooth the signal to remove MediaPipe tracking jitter
    # (Window length 15, polynomial order 3 is standard for 30fps motion data)
    window_length = min(15, len(raw_signal) if len(raw_signal) % 2 != 0 else len(raw_signal) - 1)
    smoothed_signal = savgol_filter(raw_signal, window_length=window_length, polyorder=3)

    # 3. Find the Peaks (The absolute bottom of the squat)
    # In MediaPipe, Y=0 is the top of the screen and Y=1 is the bottom.
    # Therefore, the bottom of the squat is the MAXIMUM Y value (a peak).
    # Use a relative prominence because normalized/world coordinates can have
    # exercise- and camera-dependent scales.
    signal_range = float(np.ptp(smoothed_signal))
    prominence = max(signal_range * 0.10, 1e-6)
    peaks, _ = find_peaks(smoothed_signal, distance=30, prominence=prominence)

    rep_segments = []
    half_window = target_frames // 2

    # 4. Slice the sequence around each detected peak
    for peak_frame in peaks:
        start_frame = peak_frame - half_window
        end_frame = peak_frame + half_window

        # Boundary check: Ensure we don't slice outside the video bounds
        if start_frame < 0:
            start_frame = 0
            end_frame = target_frames
        if end_frame > len(skeleton_sequence):
            end_frame = len(skeleton_sequence)
            start_frame = len(skeleton_sequence) - target_frames

        # Extract the specific repetition
        single_rep = skeleton_sequence[start_frame:end_frame, :]
        rep_segments.append(single_rep)

    return rep_segments, smoothed_signal, peaks

# ==========================================
# Example usage and Debug Visualization
# ==========================================
def plot_segmentation(
    smoothed_signal, peaks, output_path="auto_segmentation_plot.png", show=False
):
    """Generates a plot to prove the auto-segmentation works for the report."""
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.plot(smoothed_signal, label="Hip Y-Coordinate (Smoothed)", color="blue")
    axis.plot(
        peaks,
        np.asarray(smoothed_signal)[peaks],
        "x",
        color="red",
        markersize=10,
        label="Detected Squat Bottoms",
    )
    axis.set_title("Automated Kinematic Repetition Segmentation")
    axis.set_xlabel("Frame Number")
    axis.set_ylabel("Hip Vertical Position (Y-axis)")
    axis.invert_yaxis()
    axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    if show:
        plt.show()
    plt.close(figure)