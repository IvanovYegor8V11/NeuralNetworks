"""Variable-duration mel regressors. Lengths count valid STFT frames."""
import torch
from torch import nn


def mask_time(x, lengths):
    t = torch.arange(x.size(-1), device=x.device)
    return x.masked_fill((t >= lengths[:, None])[:, None, None, :], 0)


class StatisticalPooling(nn.Module):
    def __init__(self, variance=True):
        super().__init__()
        self.variance = variance

    def forward(self, x, lengths):
        # x: batch x channels x time. Population variance, including T=1.
        x = x.float()
        mask = torch.arange(x.size(-1), device=x.device) < lengths[:, None]
        valid = mask[:, None, :]
        mean = (x * valid).sum(-1) / lengths[:, None]
        if not self.variance:
            return mean
        var = ((x - mean.unsqueeze(-1)).square() * valid).sum(-1) / lengths[:, None]
        return torch.cat((mean, var), dim=1)


class STPNet(nn.Module):
    def __init__(self, num_classes=2, depth=18, *, resnet=False, weights=None, variance=True):
        super().__init__()
        self.resnet = resnet
        if resnet:
            from torchvision.models import resnet18

            if depth != 18:
                raise ValueError("Only ResNet-18 is supported")
            base = resnet18(weights=None)
            if weights is not None:
                base.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            conv = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                conv.weight.copy_(base.conv1.weight.sum(1, keepdim=True))
            self.stem = nn.Sequential(conv, base.bn1, base.relu)
            self.pool = base.maxpool
            self.blocks = nn.ModuleList(
                block for stage in (base.layer1, base.layer2, base.layer3, base.layer4)
                for block in stage
            )
            channels = 512
        else:
            channels = 1
            self.blocks = nn.ModuleList()
            for out in (32, 64, 128, 256):
                self.blocks.append(nn.Sequential(
                    nn.Conv2d(channels, out, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out), nn.ReLU(),

                ))
                channels = out
        self.stats = StatisticalPooling(variance)
        self.head = nn.Sequential(nn.Linear(channels * (2 if variance else 1), 128),
                                  nn.ReLU(), nn.Dropout(.3), nn.Linear(128, num_classes),
                                  nn.Tanh())

    def forward(self, data, lengths=None):
        x = data.unsqueeze(1) if data.ndim == 3 else data
        if lengths is None:
            lengths = x.new_full((len(x),), x.size(-1), dtype=torch.long)
        x = mask_time(x, lengths)
        if self.resnet:
            lengths = (lengths + 1) // 2
            x = mask_time(self.stem(x), lengths)
            lengths = (lengths + 1) // 2
            x = mask_time(self.pool(x), lengths)
            for block in self.blocks:
                skip = x if block.downsample is None else block.downsample(x)
                if block.stride == 2:
                    lengths = (lengths + 1) // 2
                x = mask_time(block.relu(block.bn1(block.conv1(x))), lengths)
                x = mask_time(block.relu(block.bn2(block.conv2(x)) + skip), lengths)
        else:
            for i, block in enumerate(self.blocks):
                x = mask_time(block(x), lengths)
                if i < 3:
                    lengths = (lengths + 1) // 2
                    x = nn.functional.max_pool2d(x, 2, ceil_mode=True)
        return self.head(self.stats(x.mean(2), lengths))
