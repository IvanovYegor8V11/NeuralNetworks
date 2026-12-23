import random

import cv2
import numpy as np


class TorchImageProcessor:
    def __init__(
        self, image_size, is_color, mean, scale, crop_size=0, pad=0,
        color="BGR", use_cutout=False, use_mirroring=False,
        use_random_crop=False, use_center_crop=False, use_random_gray=False,
    ):
        self.size = ((image_size["width"], image_size["height"])
                     if isinstance(image_size, dict) else tuple(image_size))
        self.is_color = is_color
        self.mean, self.scale = mean, scale
        self.crop = crop_size
        self.pad = pad
        self.color = color
        self.cutout = use_cutout
        self.mirror = use_mirroring
        self.random_crop = use_random_crop
        self.center_crop = use_center_crop
        self.gray = use_random_gray

    def load(self, path):
        image = path if isinstance(path, np.ndarray) else cv2.imread(
            str(path), cv2.IMREAD_COLOR if self.is_color else cv2.IMREAD_GRAYSCALE
        )
        if image is None:
            raise OSError(f"Cannot read image: {path}")
        if not self.is_color and image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self.is_color and self.color == "RGB":
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)

    def transform(self, image):
        if self.pad:
            image = cv2.copyMakeBorder(image, *([self.pad] * 4), cv2.BORDER_REFLECT_101)
        n = self.crop
        if n and (self.random_crop or self.center_crop):
            h, w = image.shape[:2]
            if n > min(h, w):
                raise ValueError("Crop exceeds image size")
            y, x = (random.randint(0, d - n) if self.random_crop else (d - n) // 2
                    for d in (h, w))
            image = image[y:y+n, x:x+n]
        if self.mirror and random.random() < 0.5:
            image = image[:, ::-1]
        if self.is_color and self.gray and random.random() < 0.5:
            code = cv2.COLOR_RGB2GRAY if self.color == "RGB" else cv2.COLOR_BGR2GRAY
            image = cv2.cvtColor(cv2.cvtColor(image, code), cv2.COLOR_GRAY2BGR)
        image = (image.astype(np.float32) - self.mean) * self.scale
        if self.cutout and random.random() < 0.5:
            h, w = image.shape[:2]
            side = max(1, min(h, w) // 4)
            y, x = random.randint(0, h-side), random.randint(0, w-side)
            image[y:y+side, x:x+side] = 0
        return image if image.ndim == 3 else image[..., None]

    def process(self, image_path):
        return self.transform(self.load(image_path)).transpose(2, 0, 1)
