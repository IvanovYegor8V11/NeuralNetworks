from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms.functional import rgb_to_grayscale


class TorchImageProcessor:
    """OpenCV input, batched tensor transforms. Width and height are in OpenCV order."""

    def __init__(self, image_size, is_color=True, mean=127.5, scale=1/127.5,
                 crop_size=0, pad=0, color="BGR", use_cutout=False,
                 use_mirroring=False, use_random_crop=False, use_center_crop=False,
                 use_random_gray=False):
        self.size = tuple(image_size)
        self.is_color, self.color = is_color, color
        self.mean, self.scale = mean, scale
        self.crop, self.pad = crop_size, pad
        self.mirror, self.cutout = use_mirroring, use_cutout
        self.random_crop, self.center = use_random_crop, use_center_crop
        self.gray = use_random_gray

    @staticmethod
    def read_rgb(path, size):
        image = cv2.imread(str(path)) if isinstance(path, (str, Path)) else path
        if image is None:
            raise OSError(f"Cannot read {path}")
        return cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2RGB)

    def batch(self, images):
        """NHWC RGB bytes to normalized NCHW float, on the input device."""
        x = images.permute(0, 3, 1, 2).float()
        n, _, h, w = x.shape
        device = x.device

        def chance(p):
            return torch.rand(n, 1, 1, 1, device=device) < p

        if self.pad:
            x = F.pad(x, [self.pad]*4, mode="reflect")
            h, w = x.shape[-2:]
        if self.random_crop or self.center:
            side = self.crop or min(self.size)
            if side > min(h, w):
                raise ValueError("Crop larger than padded frame")
            if self.random_crop:
                row = torch.randint(h-side+1, (n,1,1), device=device)
                col = torch.randint(w-side+1, (n,1,1), device=device)
                axis = torch.arange(side, device=device)
                x = x.permute(0,2,3,1)[torch.arange(n, device=device)[:,None,None],
                                        row+axis[:,None], col+axis].permute(0,3,1,2)
            else:
                i, j = (h-side)//2, (w-side)//2
                x = x[:, :, i:i+side, j:j+side]
            h = w = side
        if self.mirror:
            x = torch.where(chance(.5), x.flip(3), x)
        if not self.is_color:
            x = rgb_to_grayscale(x)
        elif self.gray:
            x = torch.where(chance(.1), rgb_to_grayscale(x), x)
        if self.color == "BGR" and self.is_color:
            x = x.flip(1)
        mean = x.new_tensor(self.mean).reshape(1,-1,1,1)
        scale = x.new_tensor(self.scale).reshape(1,-1,1,1)
        x = (x - mean) * scale
        if self.cutout:
            def stripe(length):
                center = torch.randint(length, (n,1), device=device)
                return (torch.arange(length, device=device)-center).abs() < max(1,length//10)
            mask = stripe(h)[:,None,:,None] & stripe(w)[:,None,None,:]
            x = x.masked_fill(mask & chance(.25), 0)
        return x

    def process(self, image_path):
        image = self.read_rgb(image_path, self.size)
        return self.batch(torch.from_numpy(image)[None])[0].contiguous().numpy()
