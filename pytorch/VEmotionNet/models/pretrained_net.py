from torch import nn


class CNNNet(nn.Module):
    """Single-frame regression of valence and arousal."""

    def __init__(self, num_classes=2, depth=None, data_size=None, emb_name=None,
                 pretrain_weight=None, channels=3):
        super().__init__()
        layers = []
        for width in (8, 16, 32):
            layers.extend([
                nn.Conv2d(channels, width, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
            ])
            channels = width
        self.net = nn.Sequential(
            *layers, nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
            nn.Linear(32 * 9, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes), nn.Tanh(),
        )

    def forward(self, data):
        if data.ndim == 5 and data.shape[2] == 1:
            data = data.squeeze(2)
        return self.net(data)
