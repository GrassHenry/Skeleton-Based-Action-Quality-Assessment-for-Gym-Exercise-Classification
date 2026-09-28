# Exercise Form Quality Classifier

This project classifies exercise videos as `good` (label 0) or `bad` (label 1) for squat, push_up, bicep_curl, shoulder, tricep, abs, and back.

## Dataset layout

```text
dataset_exercise_quality/
  squat/good/*.mp4
  squat/bad/*.mp4
  push_up/good/*.mp4
  push_up/bad/*.mp4
  ...
```

The subject identifier is inferred from filenames containing `subject`, `person`, or `athlete`; otherwise the video filename stem is returned as `subject` metadata.

## Setup and usage

```bash
pip install -r requirements.txt
python run.py --model 3dcnn --data_dir ./data
```

## Offline skeleton extraction

Install the MediaPipe dependency and extract fixed-length pose sequences before training the skeleton model:

```bash
pip install -r requirements.txt
python extract_skeletons.py --input_dir ./data --output_dir ./processed_data
```

The extractor uses `mediapipe.solutions.pose`; the requirements pin MediaPipe to `0.10.21` because newer MediaPipe 1.x packages expose only the Tasks API and do not provide `mp.solutions`.

The script recursively processes `.mp4` and `.avi` files. Each video becomes a `(16, 132)` float32 NumPy array containing 33 MediaPipe pose landmarks with `x`, `y`, `z`, and visibility values per frame. The X/Y/Z coordinates are centered on the midpoint of the left and right hips (landmarks 23 and 24), while visibility values are unchanged. Short videos are zero-padded, longer videos are truncated to 16 frames, and frames without a detected pose remain zero-filled. The `good` and `bad` directory structure, including exercise subdirectories, is preserved. Rerun extraction after this normalization change to replace older absolute-coordinate arrays.

Train the lightweight skeleton LSTM from those arrays:

```bash
python run.py --model skeleton_lstm --skeleton_dir ./processed_data
```

For a single-exercise experiment with lower memory use:

```bash
python run.py --model skeleton_lstm --skeleton_dir ./processed_data --exercise squat --batch_size 32
```

The skeleton model receives tensors shaped `(batch, 16, 132)`. Skeleton training defaults to `squat` through `SKELETON_EXERCISE_FILTER`; pass `--exercise` to select another exercise. A test accuracy of `0.5462` is only slightly above the balanced-data random baseline of `0.5000`, so it should be treated as an initial baseline rather than a reliable classifier. Skeleton loaders split by subject, so no subject's extracted videos appear in more than one split.

All three original model choices can now consume skeleton input by adding `--input_type skeleton`:

```bash
python run.py --model 3dcnn --input_type skeleton --skeleton_dir ./processed_data
python run.py --model cnn_lstm --input_type skeleton --skeleton_dir ./processed_data
python run.py --model transformer --input_type skeleton --skeleton_dir ./processed_data
```

These names select skeleton-specific temporal implementations: Conv1d for `3dcnn`, a frame encoder plus LSTM for `cnn_lstm`, and a temporal Transformer for `transformer`. `skeleton_lstm` remains available as an alias for the original skeleton LSTM.

Select `3dcnn`, `cnn_lstm`, or `transformer` with `--model`. The runner performs a 70/15/15 subject-disjoint split, trains with weighted cross entropy and mixed precision on CUDA, saves the best checkpoint, and evaluates the test set. Training uses deterministic crops by default for a stable baseline; set `AUGMENT_TRAIN = True` in `config.py` after the baseline learns reliably.

The default `3dcnn` uses torchvision's Kinetics-400-pretrained R3D-18 backbone and replaces its final layer with a two-class head. This is larger than the original 1.16M-parameter scratch CNN, but gives the model useful spatial and motion features before fine-tuning. Use `--scratch_3dcnn` only for the lightweight randomly initialized comparison.

To isolate one exercise and prevent subject leakage:

```bash
python run.py --model 3dcnn --data_dir ./data --exercise squat --fast
```

Subject IDs are extracted from names such as `subject_001_abs_bad_front.mp4`; every video from one subject is assigned to exactly one split.

## Faster and lower-memory training

Start with the low-memory preset:

```bash
python run.py --model 3dcnn --data_dir ./data --fast
```

`--fast` uses a physical batch size of 2, 16 sampled frames, and 112px frames instead of 8, 32, and 224px. To preserve a larger effective batch while keeping RAM usage low, use gradient accumulation:

```bash
python run.py --model 3dcnn --data_dir ./data --batch_size 2 --accumulation_steps 4 --num_frames 16 --frame_size 112
```

The second command performs optimizer updates approximately as if the batch size were 8, while only holding two videos in memory at once. Reduce `--batch_size` first when RAM is the constraint, reduce `--num_frames` when temporal compute is the constraint, and reduce `--frame_size` when convolutional compute and activation memory are the constraint. The loader also decodes sampled frames sequentially, avoiding slow random seeks through compressed videos.

Sampled frames are cached as compressed arrays under `outputs/video_cache/`. The first pass populates this disk cache; subsequent epochs and retraining runs reuse the decoded clips without storing the whole dataset in RAM.

Outputs are written to `outputs/`, including checkpoints, loss/accuracy curves, a confusion matrix, and an error-analysis image.

The ViT architecture uses torchvision's ViT-B/16 frame encoder. Set `PRETRAINED_VIT = True` in `config.py` when pretrained weights are available or network access is configured; it defaults to `False` so the pipeline can run offline.
