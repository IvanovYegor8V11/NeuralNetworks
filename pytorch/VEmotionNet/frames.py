"""Compact RGB cache for the six paired experiments, without landmark tensors."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib

import numpy as np
import yaml

from pytorch.common.image_processor import TorchImageProcessor


def records(dataset, count=None):
    afew = "AFEW-VA" in dataset["data_root"]
    groups = {}
    with open(dataset.get("file_list") or dataset["test_file_list"], encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue
            path, a, b, _ = line.split(maxsplit=3)
            path = path.replace("\\", "/")
            va = (float(a)/10, float(b)/10) if afew else (float(b), float(a))
            groups.setdefault(path.rsplit("/", 1)[0], []).append((path, *va))
    for clip, frames in enumerate(groups.values()):
        indices = range(len(frames)) if count is None else (
            (2*i+1)*len(frames)//(2*count) for i in range(count)
        )
        for i in indices:
            yield (*frames[i], clip)


def load(cfg, split):
    params = cfg["lab4"]
    dataset = cfg["test"]["dataset"] if split == "test" else cfg["dataset"][split]
    rows = list(records(dataset, params["epochs"] if split == "train" else None))
    if "omg_test_sources" in params and split != "valid":
        from pytorch.VEmotionNet.omg_holdout import source
        held = set(params["omg_test_sources"])
        indices = {}
        rows = [(path, v, a, indices.setdefault(clip, len(indices)))
                for path, v, a, clip in rows if (source(path) in held) == (split == "test")]
    size = cfg["preproc"]["data_frame"]["width"]
    key = hashlib.sha256(str((dataset, rows, size)).encode()).hexdigest()[:16]
    path = Path(params["output"]) / "cache" / f"{split}-{key}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    names, v, a, clips = map(np.array, zip(*rows))
    if not path.exists():
        def read(name):
            return TorchImageProcessor.read_rgb(Path(dataset["data_root"]) / name, (size, size))

        tmp = path.with_suffix(".tmp")
        data = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                         shape=(len(rows), size, size, 3))
        with ThreadPoolExecutor(8) as pool:
            for start in range(0, len(rows), 512):
                images = list(pool.map(read, names[start:start+512]))
                data[start:start+len(images)] = images
        del data
        tmp.replace(path)
    print(split, len(rows), "frames,", clips[-1]+1, "clips", flush=True)
    return np.load(path, mmap_mode="c"), np.column_stack((v,a)).astype("f"), clips, names


if __name__ == "__main__":
    config = yaml.safe_load(Path(__file__).with_name("config.yml").read_text())
    for name in ("train", "valid", "test"):
        load(config, name)
