import torch
from torch import nn


class StatisticalPooling(nn.Module):
    def forward(self, x, mask):
        count = mask.sum(2)
        mean = (x * mask).sum(2) / count
        variance = ((x - mean.unsqueeze(2)).square() * mask).sum(2) / count
        return torch.cat((mean, variance), dim=1)


class STPNet(nn.Module):
    def __init__(self, num_classes=2, depth=3, bins=64):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Conv1d(48 if i else bins, 48, 5, padding=2) for i in range(depth)
        )
        self.pool = StatisticalPooling()
        self.head = nn.Sequential(nn.Linear(96, 32), nn.ReLU(), nn.Linear(32, num_classes))

    def forward(self, data, lengths=None):
        # Each frequency band is a channel. Keep the time dimension unchanged.
        if lengths is None:
            lengths = data.new_full((len(data),), data.size(2))
        mask = torch.arange(data.size(2), device=data.device) < lengths[:, None, None]
        x = data * mask
        for layer in self.layers:
            x = layer(x).relu() * mask
        return self.head(self.pool(x, mask))
