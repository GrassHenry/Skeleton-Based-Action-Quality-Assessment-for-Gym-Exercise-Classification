"""Central configuration for the exercise-quality video classifier."""
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset_exercise_quality"
OUTPUT_DIR = ROOT / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

EXERCISES = ["squat", "push_up", "bicep_curl", "shoulder", "tricep", "abs", "back"]
CLASS_NAMES = ["good", "bad"]
NUM_CLASSES = 2
NUM_FRAMES = 32
FRAME_SIZE = 224
SKELETON_FRAMES = 16
SKELETON_FEATURES = 132
SKELETON_EXERCISE_FILTER = "squat"
AUGMENT_TRAIN = False

# Training hyperparameters. Use CLI overrides for low-memory experiments.
BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 1
EPOCHS = 40
LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0  # Safe default for Windows and notebook execution.
EARLY_STOPPING_PATIENCE = 10
PIN_MEMORY = torch.cuda.is_available()
CACHE_VIDEO_FRAMES = True
VIDEO_CACHE_DIR = OUTPUT_DIR / "video_cache"

# Practical fast/low-memory presets: 16 frames at 112px is usually a good start.
FAST_NUM_FRAMES = 16
FAST_FRAME_SIZE = 112

# ViT weights are opt-in so a first run works without downloading weights.
PRETRAINED_VIT = False
PRETRAINED_3DCNN = True
VIT_FREEZE_BACKBONE = False
TEMPORAL_DIM = 256
TEMPORAL_HEADS = 8
TEMPORAL_LAYERS = 2
TEMPORAL_DROPOUT = 0.1

# Compatibility aliases for older files retained in this archive.
MODEL_TYPE = "cnn_lstm"
FRAME_COUNT = NUM_FRAMES
VIDEO_SIZE = FRAME_SIZE
CHANNELS = 3
ACTION_CLASSES = EXERCISES
INPUT_FRAMES = NUM_FRAMES

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
