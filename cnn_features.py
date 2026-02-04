import numpy as np
import torch
from torch import nn


class SimpleCNN(nn.Module):
    """
    A small CNN that converts a log-mel patch into a fixed-length feature vector.
    """
    def __init__(self, in_channels=1, feature_dim=128):
        super().__init__()
        self.feature_dim = feature_dim
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, feature_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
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
            seg = seg.astype(np.float32, copy=False)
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
            seg = seg.astype(np.float32, copy=False)
            x = torch.from_numpy(seg).unsqueeze(0).unsqueeze(0).to(device)
            feat = model(x).cpu().numpy().reshape(-1, 1)
            columns.append(feat)

    feature_matrix = np.concatenate(columns, axis=1)
    return feature_matrix
