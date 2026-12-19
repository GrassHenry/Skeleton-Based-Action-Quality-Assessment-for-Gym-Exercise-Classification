"""Save a temporal self-attention heatmap for one segmented sequence."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

try:
    from . import config
    from .models import SeqTransformer
except ImportError:
    import config
    from models import SeqTransformer


def _prepare_sequence(path: Path):
    sequence = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    if sequence.ndim != 2 or sequence.shape[1] != config.SKELETON_FEATURES:
        raise ValueError(
            f"Expected (frames, {config.SKELETON_FEATURES}), got {sequence.shape}"
        )
    frame_count = min(sequence.shape[0], config.SKELETON_FRAMES)
    prepared = np.zeros((config.SKELETON_FRAMES, config.SKELETON_FEATURES), dtype=np.float32)
    prepared[:frame_count] = sequence[:frame_count]
    mask = np.ones(config.SKELETON_FRAMES, dtype=bool)
    mask[:frame_count] = False
    return torch.from_numpy(prepared).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0)


def main(sequence_path: str, checkpoint: str | None, output: str):
    sequence, padding_mask = _prepare_sequence(Path(sequence_path))
    model = SeqTransformer().to(config.DEVICE)
    if checkpoint:
        state = torch.load(checkpoint, map_location=config.DEVICE)
        model.load_state_dict(state.get("model_state_dict", state))
    model.eval()
    with torch.no_grad():
        _, attention_layers = model(
            sequence.to(config.DEVICE), padding_mask=padding_mask.to(config.DEVICE),
            return_attention=True,
        )
    attention = torch.stack(attention_layers).mean(dim=(0, 1, 2)).cpu().numpy()
    valid_frames = (~padding_mask[0]).sum().item()
    attention = attention[:valid_frames, :valid_frames]

    plt.figure(figsize=(8, 6))
    sns.heatmap(attention, cmap="mako", cbar_kws={"label": "Attention weight"})
    plt.xlabel("Source Frames")
    plt.ylabel("Target Frames")
    plt.title("SeqTransformer temporal attention")
    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()
    print(f"Saved: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sequence", help="Path to one segmented .npy sequence")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default="attention_heatmap.png")
    arguments = parser.parse_args()
    main(arguments.sequence, arguments.checkpoint, arguments.output)