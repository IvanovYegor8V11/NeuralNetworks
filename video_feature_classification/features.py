"""Frame descriptors and bounded-memory extraction for both video datasets."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from pytorch.common.datasets_parsers.av_parser import AVDBParser
from pytorch.common.face_geometry import frame_geometry
from pytorch.common.paths import dataset_paths

GRID = np.mgrid[-2:3, -2:3].reshape(2, 25).astype(np.float32) / 20
WIDTH = 17 + 68 * 25


def brightness(sample, grid):
    gray = cv2.imread(sample.img_rel_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise OSError(sample.img_rel_path)
    pixels = cv2.remap(gray, grid, None, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
    return ((pixels - pixels.mean(axis=1, keepdims=True)) / 255).ravel()


def calc_features(data, pool):
    samples = [s for clip in data for s in clip.data_samples]
    points = np.asarray([s.landmarks for s in samples], dtype=np.float32)
    features = np.empty((len(samples), WIDTH), dtype=np.float32)
    features[:, :17] = frame_geometry(points)
    # Rotate and scale the sampling grid with the interocular vector.
    eyes = points[:, 42:48].mean(1) - points[:, 36:42].mean(1)
    vertical = np.column_stack((-eyes[:, 1], eyes[:, 0]))
    offsets = eyes[:, None] * GRID[0, :, None] + vertical[:, None] * GRID[1, :, None]
    grids = points[:, :, None] + offsets[:, None]
    features[:, 17:] = list(pool.map(brightness, samples, grids))
    if not np.isfinite(features).all():
        raise ValueError("Non-finite face descriptors")
    return features, np.array([s.labels for s in samples], dtype=np.int32)


class FeatureWriter(AVDBParser):
    """Flush complete clips in batches instead of holding all OMG frames in RAM."""

    def __init__(self, dataset, split, prefix):
        self.targets, self.lengths, self.labels = [], [], []
        self.pending = 0
        with prefix.with_suffix(".bin").open("wb") as self.file, ThreadPoolExecutor(8) as self.pool:
            super().__init__(*dataset_paths(dataset, split))
            self.flush()
        np.savez(prefix.with_suffix(".npz"), targets=np.concatenate(self.targets),
                 lengths=self.lengths, labels=self.labels)

    def _append_clip(self, samples):
        super()._append_clip(samples)
        self.pending += len(samples)
        if self.pending >= 1024:
            self.flush()

    def flush(self):
        if not self.data:
            return
        x, y = calc_features(self.data, self.pool)
        x.tofile(self.file)
        self.targets.append(y)
        self.lengths.extend(len(c.data_samples) for c in self.data)
        self.labels.extend(c.labels for c in self.data)
        self.data.clear()
        self.pending = 0


def prepare(dataset, split, directory):
    directory.mkdir(parents=True, exist_ok=True)
    prefix = directory / (dataset + "_" + split)
    meta = prefix.with_suffix(".npz")
    binary = prefix.with_suffix(".bin")
    if not meta.exists() or not binary.exists():
        print("Extracting", prefix, flush=True)
        FeatureWriter(dataset, split, prefix)
    with np.load(meta) as arrays:
        y, lengths, labels = (arrays[k] for k in ("targets", "lengths", "labels"))
    x = np.memmap(binary, mode="r", dtype=np.float32, shape=(len(y), WIDTH))
    print(dataset, split, len(lengths), x.shape, np.unique(y, return_counts=True), flush=True)
    return x, y, lengths, labels

