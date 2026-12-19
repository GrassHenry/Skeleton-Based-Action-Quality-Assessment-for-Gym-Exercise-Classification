# Exercise Action-Quality Classifier

This project classifies squat form as Good (`0`) or Bad (`1`) from 136-feature MediaPipe skeleton sequences: 132 hip-centered landmark values plus four geometric angles.

## Structure

- `extract_skeletons.py`: extracts continuous `(frames, 136)` arrays from videos.
- `segment_dataset.py`: detects repetitions and writes fixed `(64, 136)` segments.
- `skeleton_dataset.py`: loads arrays, pads model inputs, and preserves subject groups.
- `models.py`: BiLSTM, CNN-LSTM, and SeqTransformer models.
- `train.py`: training and subject-disjoint GroupKFold evaluation.
- `plot_attention.py`: saves a temporal attention heatmap for one segment.
- `data/`: raw videos and extracted arrays.
- `segmented_data/`: repetition segments used by the benchmark.
- `outputs/`: checkpoints and evaluation plots.

## Install

Run all commands from `project/`:

```bash
pip install -r requirements.txt
```

## Reproduce the dataset

Extract continuous skeleton sequences:

```bash
python extract_skeletons.py --input_dir ./data --output_dir ./processed_data
```

Segment Good and Bad squat sequences separately:

```bash
python segment_dataset.py --input_dir ./processed_data/squat/good --output_dir ./segmented_data/squat/good --plot_path ./segmentation_good.png
python segment_dataset.py --input_dir ./processed_data/squat/bad --output_dir ./segmented_data/squat/bad --plot_path ./segmentation_bad.png
```

## Five-fold SeqTransformer benchmark

Run subject-disjoint GroupKFold evaluation on the segmented 136-feature data:

```bash
python run.py --model transformer --cross_validate --skeleton_dir ./segmented_data --exercise squat
```

This prints fold and mean/std accuracy, binary precision, recall, and F1. It also saves `outputs/confusion_matrix.png` and `outputs/roc_curve.png` with the ROC AUC in the legend.

## Attention visualization

Use any segmented sequence. A checkpoint is optional; without one, the script visualizes an initialized model.

```bash
python plot_attention.py ./segmented_data/squat/good/SEGMENT.npy
python plot_attention.py ./segmented_data/squat/good/SEGMENT.npy --checkpoint ./outputs/checkpoints/best_transformer_skeleton.pth
```

The heatmap is saved as `attention_heatmap.png`, with source frames on the x-axis and target frames on the y-axis.
