import hashlib
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18


class CNNNet(nn.Module):
    """Single-frame regression, also accepts legacy N,C,1,H,W batches."""

    def __init__(self, num_classes=2, depth=18, data_size=None, emb_name=None,
                 pretrain_weight=None, architecture="resnet18"):
        super().__init__()
        if architecture == "simple":
            layers = []
            channels = 3
            for width in (32, 64, 128, 256):
                layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                               nn.BatchNorm2d(width), nn.ReLU(inplace=True), nn.MaxPool2d(2)])
                channels = width
            self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                     nn.Dropout(.3), nn.Linear(channels, num_classes))
        elif architecture == "resnet18" and depth == 18:
            self.net = resnet18(weights=None)
            if pretrain_weight:
                path = Path(pretrain_weight)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec":
                    raise ValueError("Expected official ResNet-18 ImageNet V1 weights")
                self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)
        else:
            raise ValueError(architecture)

    def forward(self, data):
        if data.ndim == 5:
            data = data.squeeze(2)
        return self.net(data)
