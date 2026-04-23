import numpy as np
import torch
from torch import nn


def _pad_segment_for_cnn(seg: np.ndarray, min_hw: int = 8) -> np.ndarray:
    if seg.size == 0:
        seg = np.zeros((1, 1), dtype=np.float32)
    else:
        seg = seg.astype(np.float32, copy=False)

    if seg.ndim == 1:
        seg = seg[:, None]
    elif seg.ndim != 2:
        raise ValueError(f"Expected 2D segment, got shape={seg.shape}")

    h, w = seg.shape
    pad_h = max(0, min_hw - h)
    pad_w = max(0, min_hw - w)
    if pad_h > 0 or pad_w > 0:
        seg = np.pad(seg, ((0, pad_h), (0, pad_w)), mode="constant")
    return seg


class ResidualConvBlock(nn.Module):
    """Conv-BN-LeakyReLU-MaxPool block with a pooled skip connection."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        if in_channels != out_channels:
            self.skip_proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        else:
            self.skip_proj = nn.Identity()
        self.skip_pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip_pool(self.skip_proj(x))
        out = self.main(x)
        return out + residual


class SimpleCNN(nn.Module):
    """
    A small CNN that converts a log-mel patch into a fixed-length feature vector.
    """

    def __init__(self, in_channels=1, feature_dim=128):
        super().__init__()
        self.feature_dim = feature_dim
        self.net = nn.Sequential(
            ResidualConvBlock(in_channels, 64),
            ResidualConvBlock(64, 128),
            ResidualConvBlock(128, 64),
            nn.Conv2d(64, feature_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(feature_dim),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x):
        x = self.net(x)
        return x.flatten(1)


def extract_cnn_features(labeled_context, n_columns, model=None, device="cpu"):
    """
    Split labeled_context into n_columns time segments and extract CNN features.

    Returns a matrix with shape (feature_dim, n_columns) to match
    "m feature rows and n columns".
    """
    if labeled_context.ndim != 2:
        raise ValueError("labeled_context must be a 2D array (n_mels, n_frames)")
    if n_columns <= 0:
        raise ValueError("n_columns must be positive")

    if model is None:
        model = SimpleCNN()
    model = model.to(device)
    model.eval()

    segments = np.array_split(labeled_context, n_columns, axis=1)
    features = []

    with torch.no_grad():
        for seg in segments:
            if seg.size == 0:
                # pad empty segments with zeros
                seg = np.zeros((labeled_context.shape[0], 1), dtype=np.float32)
            seg = _pad_segment_for_cnn(seg, min_hw=8)
            x = torch.from_numpy(seg).unsqueeze(0).unsqueeze(0).to(device)
            feat = model(x).cpu().numpy().reshape(-1)
            features.append(feat)

    feature_matrix = np.stack(features, axis=1)
    return feature_matrix


def extract_cnn_features_per_slice(labeled_context, n_columns, model=None, device="cpu"):
    """
    Split labeled_context into n_columns slices, extract an (m x 1) feature vector
    per slice, and concatenate to form an (m x n_columns) feature matrix.
    """
    if labeled_context.ndim != 2:
        raise ValueError("labeled_context must be a 2D array (n_mels, n_frames)")
    if n_columns <= 0:
        raise ValueError("n_columns must be positive")

    if model is None:
        model = SimpleCNN()
    model = model.to(device)
    model.eval()

    segments = np.array_split(labeled_context, n_columns, axis=1)
    columns = []

    with torch.no_grad():
        for seg in segments:
            if seg.size == 0:
                seg = np.zeros((labeled_context.shape[0], 1), dtype=np.float32)
            seg = _pad_segment_for_cnn(seg, min_hw=8)
            x = torch.from_numpy(seg).unsqueeze(0).unsqueeze(0).to(device)
            feat = model(x).cpu().numpy().reshape(-1, 1)
            columns.append(feat)

    feature_matrix = np.concatenate(columns, axis=1)
    return feature_matrix
