from pathlib import Path

import torch
import yaml

from pytorch.common.paths import PROJECT_ROOT


def load_config(filename, host="local"):
    """Read flat local configs or the original per-host path mappings."""
    with open(filename, encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

    def resolve(value):
        if isinstance(value, dict):
            value = value[host]
        return str(PROJECT_ROOT / Path(value).expanduser()) if value else None

    for split, paths in cfg["dataset"].items():
        if "data_root" not in paths:
            paths = paths[host]
        cfg["dataset"][split] = {k: resolve(v) for k, v in paths.items()}
    for paths in (cfg["logging"], cfg["test"]["dataset"]):
        for key, path in paths.items():
            paths[key] = resolve(path)
    cfg["ini_net"] = resolve(cfg["ini_net"])
    cfg["test"]["file_model"] = resolve(cfg["test"]["file_model"])

    if not torch.cuda.is_available():
        cfg["train"]["cuda_device"] = cfg["test"]["cuda_device"] = -1
    if -1 in (cfg["train"]["cuda_device"], cfg["test"]["cuda_device"]):
        cfg["batch_proc"]["use_pin_memory"] = False
    return cfg
