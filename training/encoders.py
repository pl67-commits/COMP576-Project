import torch.nn.functional as F
from torch import nn


class Encoder(nn.Module):
    def __init__(self, in_channels, dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=3, padding=2, dilation=2),  # receptive field ≈ 1 bar
            nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.proj = nn.Linear(128, dim)

    def forward(self, x):              # x: [B, C, T], any T >= 2
        h = self.conv(x).mean(dim=2)   # global average pooling replaces flatten
        return F.normalize(self.proj(h), dim=1)
