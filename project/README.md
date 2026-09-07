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
python run.py --model cnn_lstm --data_dir ./data
```

Select `3dcnn`, `cnn_lstm`, or `transformer` with `--model`. The runner performs a stratified 70/15/15 split, trains with weighted cross entropy and mixed precision on CUDA, saves the best checkpoint, and evaluates the test set.

Outputs are written to `outputs/`, including checkpoints, loss/accuracy curves, a confusion matrix, and an error-analysis image.

The ViT architecture uses torchvision's ViT-B/16 frame encoder. Set `PRETRAINED_VIT = True` in `config.py` when pretrained weights are available or network access is configured; it defaults to `False` so the pipeline can run offline.
