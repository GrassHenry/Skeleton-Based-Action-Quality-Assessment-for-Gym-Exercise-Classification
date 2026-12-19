"""Plot hip-Y kinematic repetition segmentation for one continuous sequence."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from .preprocess_skeletons import auto_segment_reps
except ImportError:
    from preprocess_skeletons import auto_segment_reps


HIP_Y_INDEX = (23 * 4) + 1


def plot_segmentation(sequence_path: Path, output_path: Path, target_frames: int = 64):
    sequence = np.load(sequence_path, allow_pickle=False)
    segments, smoothed_signal, peaks = auto_segment_reps(
        sequence, target_frames=target_frames
    )
    if not len(peaks):
        raise RuntimeError(f"No kinematic peaks detected in {sequence_path}")

    raw_signal = sequence[:, HIP_Y_INDEX]
    selected_peak = int(peaks[0])
    half_window = target_frames // 2
    window_start = max(0, selected_peak - half_window)
    window_end = min(len(raw_signal), window_start + target_frames)
    window_start = max(0, window_end - target_frames)

    figure, axis = plt.subplots(figsize=(12, 5.5))
    frames = np.arange(len(raw_signal))
    axis.plot(
        frames, raw_signal, color="0.45", linewidth=2.2, label="Raw left hip Y"
    )
    axis.plot(
        frames, smoothed_signal, color="tab:blue", linewidth=3.0,
        label="Savitzky-Golay smoothed hip Y",
    )
    axis.scatter(
        peaks, np.asarray(smoothed_signal)[peaks], color="tab:red", s=90, zorder=4,
        label="Detected squat bottom",
    )
    axis.axvspan(
        window_start, window_end - 1, color="tab:orange", alpha=0.22,
        label=f"Selected {target_frames}-frame window",
    )
    axis.axvline(selected_peak, color="tab:red", linestyle="--", linewidth=2.0)
    axis.annotate(
        f"peak frame {selected_peak}",
        xy=(selected_peak, smoothed_signal[selected_peak]),
        xytext=(selected_peak + 8, smoothed_signal[selected_peak]),
        arrowprops={"arrowstyle": "->", "color": "tab:red", "linewidth": 1.5},
        color="tab:red",
        fontsize=13,
    )
    axis.set_title("Kinematic Squat Repetition Segmentation", fontsize=18, pad=12)
    axis.set_xlabel("Frame", fontsize=15)
    axis.set_ylabel("Left hip Y-coordinate", fontsize=15)
    axis.tick_params(axis="both", labelsize=13)
    axis.set_xlim(-10, 150)
    axis.grid(True, alpha=0.25, linewidth=1.0)
    axis.legend(loc="lower right", fontsize=12, framealpha=0.9)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300)
    plt.close(figure)
    print(f"Input sequence: {sequence_path}")
    print(f"Detected peaks: {peaks.tolist()}")
    print(f"Selected peak: {selected_peak}")
    print(f"Selected window: frames {window_start}:{window_end} ({target_frames} frames)")
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sequence",
        type=Path,
        default=Path("./processed_data/squat/good/subject_001_squat_good_diagonal.npy"),
    )
    parser.add_argument("--output", type=Path, default=Path("./segmentation_plot.png"))
    parser.add_argument("--target_frames", type=int, default=64)
    args = parser.parse_args()
    plot_segmentation(args.sequence, args.output, args.target_frames)


if __name__ == "__main__":
    main()
