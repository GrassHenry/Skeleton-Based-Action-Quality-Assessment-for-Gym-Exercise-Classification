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
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(64, 128, 3, padding=1), nn.BatchNorm3d(128), nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(128, 256, 3, padding=1), nn.BatchNorm3d(256), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, video):
        return self.classifier(self.pool(self.features(video)).flatten(1))


class Pretrained3DCNN(nn.Module):
    """Kinetics-400-pretrained R3D-18 with a two-class classification head."""

    def __init__(self, num_classes: int = config.NUM_CLASSES):
        super().__init__()
        weights = tv_models.video.R3D_18_Weights.DEFAULT
        backbone = tv_models.video.r3d_18(weights=weights)
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        self.backbone = backbone

    def forward(self, video):
        return self.backbone(video)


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


class SkeletonLSTM(nn.Module):
    """Classify an extracted pose sequence shaped ``(B, T, 132)``."""

    def __init__(self, input_size: int = config.SKELETON_FEATURES,
                 hidden_size: int = 128, num_classes: int = config.NUM_CLASSES):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=2,
                            batch_first=True, dropout=0.2, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(0.2),
            nn.Linear(hidden_size * 2, num_classes),
        )

    def forward(self, sequence):
        sequence = self.input_norm(sequence)
        outputs, _ = self.lstm(sequence)
        return self.classifier(outputs[:, -1])


class Skeleton3DCNN(nn.Module):
    """Temporal Conv1d baseline for skeleton sequences shaped ``(B,T,132)``."""

    def __init__(self, input_size=config.SKELETON_FEATURES,
                 num_classes=config.NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(input_size, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, sequence):
        features = self.features(sequence.transpose(1, 2))
        return self.classifier(self.pool(features).flatten(1))


class SkeletonCNNLSTM(nn.Module):
    """Project each pose frame before modeling its temporal sequence with an LSTM."""

    def __init__(self, input_size=config.SKELETON_FEATURES,
                 hidden_size=128, num_classes=config.NUM_CLASSES):
        super().__init__()
        self.frame_encoder = nn.Sequential(
            nn.LayerNorm(input_size), nn.Linear(input_size, 128), nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.lstm = nn.LSTM(128, hidden_size, num_layers=2,
                            batch_first=True, dropout=0.2, bidirectional=True)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, sequence):
        encoded = self.frame_encoder(sequence)
        outputs, _ = self.lstm(encoded)
        return self.classifier(outputs[:, -1])


class SkeletonTransformer(nn.Module):
    """Temporal Transformer classifier for extracted pose features."""

    def __init__(self, input_size=config.SKELETON_FEATURES,
                 embed_dim=128, num_classes=config.NUM_CLASSES):
        super().__init__()
        self.projection = nn.Linear(input_size, embed_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=8, dim_feedforward=256,
            dropout=0.1, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, sequence):
        encoded = self.encoder(self.projection(sequence))
        return self.classifier(encoded.mean(dim=1))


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


def build_model(model_name: str, pretrained_3dcnn: bool = config.PRETRAINED_3DCNN,
                skeleton_input: bool = False) -> nn.Module:
    """Construct a selected model and print its trainable parameter count."""
    if skeleton_input:
        constructors = {"3dcnn": Skeleton3DCNN, "cnn_lstm": SkeletonCNNLSTM,
                        "transformer": SkeletonTransformer, "skeleton_lstm": SkeletonLSTM}
        if model_name not in constructors:
            raise ValueError(f"Unknown skeleton model '{model_name}'")
        model = constructors[model_name]()
    elif model_name == "3dcnn" and pretrained_3dcnn:
        model = Pretrained3DCNN()
    else:
        constructors = {"3dcnn": Simple3DCNN, "cnn_lstm": CNNLSTM,
                        "transformer": VideoTransformer}
        if model_name not in constructors:
            raise ValueError(f"Unknown model '{model_name}'. Choose from {sorted(constructors)}")
        model = constructors[model_name]()
    model_kind = "skeleton" if skeleton_input else (
        "pretrained" if model_name == "3dcnn" and pretrained_3dcnn else "scratch")
    print(f"{model_name} ({model_kind}) "
          f"trainable parameters: {count_parameters(model):,}")
    return model