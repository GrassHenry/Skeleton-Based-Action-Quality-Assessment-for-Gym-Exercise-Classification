"""Configuration for the MediaPipe skeleton action-quality pipeline."""
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

EXERCISES = ["squat", "push_up", "bicep_curl", "shoulder", "tricep", "abs", "back"]
CLASS_NAMES = ["good", "bad"]
NUM_CLASSES = 2
SKELETON_FRAMES = 160
SKELETON_FEATURES = 136
SKELETON_COORDINATE_FEATURES = 132
SKELETON_EXERCISE_FILTER = "squat"
SKELETON_NOISE_STD = 0.01
SKELETON_FRAME_DROP_PROB = 0.20
SKELETON_SHIFT_PROB = 0.20
AUGMENT_TRAIN = False

# Training hyperparameters.
BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 1
EPOCHS = 40
LR = 1e-3
WEIGHT_DECAY = 1e-3
NUM_WORKERS = 0  # Safe default for Windows and notebook execution.
EARLY_STOPPING_PATIENCE = 10
PIN_MEMORY = torch.cuda.is_available()
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
