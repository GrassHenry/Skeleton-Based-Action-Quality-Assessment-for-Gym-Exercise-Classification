"""Three video classifiers operating on tensors shaped ``(B, C, T, H, W)``."""
import torch
from torch import nn
from torchvision import models as tv_models

try:
    from . import config
    from .utils import count_parameters
except ImportError:
    import config
    from utils import count_parameters


class Simple3DCNN(nn.Module):
    """Compact 3D convolutional baseline."""

    def __init__(self, num_classes: int = config.NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(3, 32, 3, padding=1), nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.MaxPool3d((2, 2, 2)),
            nn.Conv3d(32, 64, 3, padding=1), nn.BatchNorm3d(64), nn.ReLU(inplace=True),
            nn.MaxPool3d((2, 2, 2)),
            nn.Conv3d(64, 128, 3, padding=1), nn.BatchNorm3d(128), nn.ReLU(inplace=True),
            nn.MaxPool3d((2, 2, 2)),
            nn.Conv3d(128, 256, 3, padding=1), nn.BatchNorm3d(256), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, video):
        return self.classifier(self.pool(self.features(video)).flatten(1))


class CNNLSTM(nn.Module):
    """Apply a 2D CNN to each frame, then model temporal order with an LSTM."""

    def __init__(self, num_classes: int = config.NUM_CLASSES, hidden_size: int = 256):
        super().__init__()
        backbone = tv_models.resnet18(weights=None)
        self.cnn = nn.Sequential(*list(backbone.children())[:-1])
        self.lstm = nn.LSTM(512, hidden_size, num_layers=2, batch_first=True,
                            dropout=0.2)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, video):
        batch, _, frames, height, width = video.shape
        frame_features = self.cnn(video.permute(0, 2, 1, 3, 4).reshape(
            batch * frames, 3, height, width)).flatten(1)
        sequence = frame_features.reshape(batch, frames, -1)
        outputs, _ = self.lstm(sequence)
        return self.classifier(outputs[:, -1])


class VideoTransformer(nn.Module):
    """Extract per-frame ViT features and classify their temporal sequence."""

    def __init__(self, num_classes: int = config.NUM_CLASSES,
                 pretrained: bool = config.PRETRAINED_VIT):
        super().__init__()
        weights = tv_models.ViT_B_16_Weights.DEFAULT if pretrained else None
        backbone = tv_models.vit_b_16(weights=weights)
        feature_dim = backbone.heads.head.in_features
        backbone.heads = nn.Identity()
        self.vit = backbone
        if config.VIT_FREEZE_BACKBONE:
            for parameter in self.vit.parameters():
                parameter.requires_grad = False
        self.projection = nn.Linear(feature_dim, config.TEMPORAL_DIM)
        layer = nn.TransformerEncoderLayer(
            d_model=config.TEMPORAL_DIM, nhead=config.TEMPORAL_HEADS,
            dropout=config.TEMPORAL_DROPOUT, batch_first=True, norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(layer, num_layers=config.TEMPORAL_LAYERS)
        self.classifier = nn.Linear(config.TEMPORAL_DIM, num_classes)

    def forward(self, video):
        batch, _, frames, height, width = video.shape
        features = self.vit(video.permute(0, 2, 1, 3, 4).reshape(
            batch * frames, 3, height, width))
        sequence = self.projection(features).reshape(batch, frames, -1)
        sequence = self.temporal(sequence)
        return self.classifier(sequence.mean(dim=1))


def build_model(model_name: str) -> nn.Module:
    """Construct a selected model and print its trainable parameter count."""
    constructors = {"3dcnn": Simple3DCNN, "cnn_lstm": CNNLSTM,
                    "transformer": VideoTransformer}
    if model_name not in constructors:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {sorted(constructors)}")
    model = constructors[model_name]()
    print(f"{model_name} trainable parameters: {count_parameters(model):,}")
    return model