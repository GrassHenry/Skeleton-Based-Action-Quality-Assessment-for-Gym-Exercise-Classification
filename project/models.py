"""Skeleton-only sequence models ordered from baseline to highest complexity."""
import torch
from torch import nn

try:
    from . import config
    from .utils import log_trainable_parameters
except ImportError:
    import config
    from utils import log_trainable_parameters


class BidirectionalLSTM(nn.Module):
    """Baseline model that preserves information from both temporal directions."""

    def __init__(self, input_size=config.SKELETON_FEATURES, hidden_size=16,
                 num_layers=1, num_classes=config.NUM_CLASSES, dropout=0.2):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers=num_layers, batch_first=True,
            dropout=dropout, bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, num_classes),
        )

    def forward(self, sequence, padding_mask=None):
        outputs, _ = self.lstm(self.input_norm(sequence))
        return self.classifier(outputs[:, -1])


BiLSTM = BidirectionalLSTM


class CNNLSTM(nn.Module):
    """Classify skeleton sequences with local convolutions and an LSTM."""

    def __init__(self, input_size=config.SKELETON_FEATURES, hidden_size=16,
                 num_classes=config.NUM_CLASSES, dropout=0.5):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.encoder = nn.Sequential(
            nn.Conv1d(input_size, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32), nn.GELU(), nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            32, hidden_size, num_layers=1, batch_first=True,
            dropout=0.0, bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, num_classes),
        )

    def forward(self, sequence, padding_mask=None):
        encoded = self.encoder(self.input_norm(sequence).transpose(1, 2)).transpose(1, 2)
        outputs, _ = self.lstm(encoded)
        if padding_mask is None:
            summary = outputs[:, -1]
        else:
            valid_lengths = (~padding_mask).sum(dim=1).clamp_min(1)
            summary = outputs[
                torch.arange(outputs.size(0), device=outputs.device),
                valid_lengths - 1,
            ]
        return self.classifier(summary)


class SeqTransformer(nn.Module):
    """Self-attention model for temporal dependencies without recurrent bottlenecks."""

    def __init__(self, input_size=config.SKELETON_FEATURES, embed_dim=32,
                 heads=2, layers=1, num_classes=config.NUM_CLASSES, dropout=0.5,
                 pooling="mean"):
        super().__init__()
        if pooling not in {"mean", "max"}:
            raise ValueError("pooling must be 'mean' or 'max'")
        self.pooling = pooling
        self.projection = nn.Sequential(
            nn.LayerNorm(input_size), nn.Linear(input_size, embed_dim), nn.GELU(),
        )
        self.position = nn.Parameter(torch.zeros(1, config.SKELETON_FRAMES, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=heads, dim_feedforward=128,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim), nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, sequence, padding_mask=None, return_attention=False):
        encoded = self.projection(sequence) + self.position[:, :sequence.size(1)]
        attentions = []
        if return_attention:
            for layer in self.encoder.layers:
                normalized = layer.norm1(encoded)
                attended, weights = layer.self_attn(
                    normalized, normalized, normalized,
                    key_padding_mask=padding_mask,
                    need_weights=True,
                    average_attn_weights=False,
                )
                encoded = encoded + layer.dropout1(attended)
                feedforward_input = layer.norm2(encoded)
                feedforward = layer.linear2(
                    layer.dropout(layer.activation(layer.linear1(feedforward_input)))
                )
                encoded = encoded + layer.dropout2(feedforward)
                attentions.append(weights)
        else:
            encoded = self.encoder(encoded, src_key_padding_mask=padding_mask)

        if padding_mask is None:
            summary = encoded.mean(dim=1) if self.pooling == "mean" else encoded.max(dim=1).values
        else:
            valid = (~padding_mask).unsqueeze(-1)
            if self.pooling == "mean":
                valid_float = valid.to(encoded.dtype)
                summary = (encoded * valid_float).sum(dim=1) / valid_float.sum(dim=1).clamp_min(1.0)
            else:
                summary = encoded.masked_fill(~valid, float("-inf")).max(dim=1).values

        logits = self.classifier(summary)
        return (logits, attentions) if return_attention else logits


# Keep the previous public name available for evaluation scripts and checkpoints.
SequenceTransformer = SeqTransformer


MODEL_TYPES = {
    "bilstm": BidirectionalLSTM,
    "cnn_lstm": CNNLSTM,
    "transformer": SeqTransformer,
}


def build_model(model_name="bilstm"):
    try:
        model_class = MODEL_TYPES[model_name]
    except KeyError as error:
        valid_names = ", ".join(sorted(MODEL_TYPES))
        raise ValueError(f"Unknown model {model_name!r}; choose from {valid_names}") from error

    model = model_class()
    log_trainable_parameters(model, f"{model_name} model")
    return model