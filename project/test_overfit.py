"""Verify that SeqTransformer can memorize one segmented-data batch."""
import argparse

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

try:
    from . import config
    from .models import SeqTransformer
    from .skeleton_dataset import SkeletonDataset
    from .utils import log_trainable_parameters, set_seed
except ImportError:
    import config
    from models import SeqTransformer
    from skeleton_dataset import SkeletonDataset
    from utils import log_trainable_parameters, set_seed


def main(data_dir: str = "./segmented_data"):
    set_seed(config.SEED)
    dataset = SkeletonDataset(data_dir, exercise_filter="squat", augment=False)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    inputs = batch["input"].to(config.DEVICE)
    labels = batch["label"].to(config.DEVICE)
    mask = batch["padding_mask"].to(config.DEVICE)

    model = SeqTransformer().to(config.DEVICE)
    log_trainable_parameters(model, "SeqTransformer")
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    for _ in range(100):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs, padding_mask=mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(inputs, padding_mask=mask)
        final_loss = criterion(logits, labels).item()
        final_accuracy = (logits.argmax(dim=1) == labels).float().mean().item()
    print(f"Final loss: {final_loss:.6f}")
    print(f"Final accuracy: {final_accuracy:.4f}")
    if final_accuracy != 1.0:
        raise RuntimeError("SeqTransformer failed the one-batch 1.0 accuracy sanity check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./segmented_data")
    main(parser.parse_args().data_dir)